"""Scored prediction core. Loads the bundle, produces per-segment per-day quantile
triplets, runs the uncertainty engine, attaches budget-sourced spend, and returns
the canonical staging frame for the output adapter.

Imports: numpy/pandas/scipy/scikit-learn/joblib/holidays/pyyaml ONLY.
"""
from __future__ import annotations
import sklearn
import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import budget as _budget
from .core import bundle as B
from .uncertainty import montecarlo as MC


class VersionSkewError(RuntimeError):
    pass


def _predict_quantile_frame(panel, bundle, cfg):
    """Per-segment per-future-day P10/P50/P90 in revenue space, using the model's
    learned quantile spread re-anchored to the test client's own drift baseline."""
    meta = F.FeatureMeta(
        feature_columns=bundle["feature_columns"], segment_id_map=bundle["segment_id_map"],
        country=bundle["country"], tail_window=bundle["tail_window"],
        damping_phi=bundle["damping_phi"], lags=bundle["lags"],
        ewm_halflives=bundle["ewm_halflives"])
    Hmax = max(bundle["horizons"])
    X, fdf, baselines = F.build_inference_frame(panel, Hmax, meta, cfg)
    Xv = X.values
    qlog = {a: bundle["estimators"][a].predict(Xv) for a in ("0.1", "0.5", "0.9")}
    # The damped-drift baseline (recomputed from THIS client's own tail) is the
    # trustworthy level for an unseen client, so it anchors the median. The model
    # contributes only its learned daily quantile *spread* (a relative width),
    # clamped so a single noisy segment cannot blow up the interval.
    base_log = fdf["_base_log"].values
    spread_lo = np.clip(qlog["0.5"] - qlog["0.1"], 0.0, 1.5)   # log-units below median
    spread_hi = np.clip(qlog["0.9"] - qlog["0.5"], 0.0, 1.5)   # log-units above median
    fdf["p50"] = F.from_log(base_log)
    fdf["p10"] = F.from_log(base_log - spread_lo)
    fdf["p90"] = F.from_log(base_log + spread_hi)
    # monotone in revenue space
    trip = np.sort(fdf[["p10", "p50", "p90"]].values, axis=1)
    fdf[["p10", "p50", "p90"]] = trip
    return fdf[["segment_id", "channel", "campaign_type", "campaign",
                "lead_time", "p10", "p50", "p90"]]


def predict(panel, bundle, data_dir, cfg):
    """Return canonical staging DataFrame for the output adapter."""
    installed = sklearn.__version__
    trained = bundle.get("sklearn_version")
    if installed.split(".")[0] != str(trained).split(".")[0]:
        raise VersionSkewError(
            f"sklearn major mismatch: bundle trained on {trained}, installed {installed}. "
            f"Cross-major unpickling silently corrupts HGBR — refusing to predict.")

    qframe = _predict_quantile_frame(panel, bundle, cfg)
    budget_by_h, budget_source = _budget.load_budget(data_dir, cfg)

    horizons = bundle["horizons"]
    # inject the frozen, train-calibrated conformal band multiplier into the cfg the
    # Monte-Carlo engine reads, so predict-time band width matches what train calibrated.
    cfg_mc = {**cfg, "uncertainty": {**cfg["uncertainty"],
                                     "band_multiplier": bundle.get("band_multiplier", 1.0)}}
    # per-horizon spend map (budget file is per-horizon); fall back to a shared default
    spend_map = {h: (budget_by_h.get(h) or budget_by_h.get(None) or {}) for h in horizons}
    # ONE call with all horizons -> each horizon gets an independent RNG stream and the
    # correlation Cholesky is built once.
    out = MC.run(qframe, horizons=list(horizons), n_draws=cfg["uncertainty"]["n_draws"],
                 cfg=cfg_mc, seed=bundle["seed"], segment_spend=spend_map)
    out["calib_method"] = "conformal_simulate_aggregate"
    out["mc_draws"] = float(cfg["uncertainty"]["n_draws"])
    out["budget_source"] = budget_source
    return out.sort_values(["segment_level", "segment_id", "horizon_days"]).reset_index(drop=True)
