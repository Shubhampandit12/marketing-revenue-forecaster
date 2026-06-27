#!/usr/bin/env python3
"""Rolling-origin backtest: hold out the last H days, forecast the total from the
prior history, and check (a) coverage of the P10-P90 band and (b) skill vs a naive
carry-forward. Reports per-horizon P10-P90 coverage + median absolute %% error of P50
(point accuracy) vs naive carry-forward. Demonstrates the intervals are calibrated
rather than asserted.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctfx import config as C, features as F          # noqa: E402
from ctfx.ingest.load import load_panel              # noqa: E402
from ctfx.uncertainty import montecarlo as MC        # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402


def fit_triplet(X, y, seed):
    hp = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
              min_samples_leaf=30, l2_regularization=1.0, random_state=seed)
    return {a: HistGradientBoostingRegressor(loss="quantile", quantile=a, **hp).fit(X.values, y.values)
            for a in (0.1, 0.5, 0.9)}


def forecast_total(train_panel, horizon, cfg, seed, band_mult=1.0):
    X, y, meta = F.build_training_frame(train_panel, cfg)
    est = fit_triplet(X, y, seed)
    Xf, fdf, baselines = F.build_inference_frame(train_panel, horizon, meta, cfg)
    qlog = {a: est[a].predict(Xf.values) for a in (0.1, 0.5, 0.9)}
    base = fdf["_base_log"].values
    lo = np.clip(qlog[0.5] - qlog[0.1], 0, 1.5); hi = np.clip(qlog[0.9] - qlog[0.5], 0, 1.5)
    fdf["p50"] = F.from_log(base); fdf["p10"] = F.from_log(base - lo); fdf["p90"] = F.from_log(base + hi)
    fdf[["p10", "p50", "p90"]] = np.sort(fdf[["p10", "p50", "p90"]].to_numpy(), axis=1)
    qf = fdf[["segment_id", "channel", "campaign_type", "campaign", "lead_time", "p10", "p50", "p90"]]
    cfg_mc = {**cfg, "uncertainty": {**cfg["uncertainty"], "band_multiplier": band_mult}}
    staging = MC.run(qf, horizons=[horizon], n_draws=cfg["uncertainty"]["n_draws"], cfg=cfg_mc, seed=seed)
    row = staging[(staging.segment_level == "total")].iloc[0]
    return row["p10"], row["p50"], row["p90"]


def main():
    cfg = C.run_config()
    panel, _ = load_panel()
    # reflect the SHIPPED calibrated band: read the frozen multiplier from the bundle
    try:
        import joblib
        from ctfx import paths as _paths
        band_mult = joblib.load(_paths.pickle_path())["band_multiplier"]
    except Exception:
        band_mult = 1.0
    print(f"(using frozen band_multiplier={band_mult})")
    daily_total = panel.groupby("date")["revenue"].sum().sort_index()
    dates = daily_total.index
    results = []
    # a few rolling origins per horizon
    for H in cfg["horizons"]:
        for back in (0, 30, 60):
            origin_idx = len(dates) - H - back
            if origin_idx < 120:
                continue
            origin = dates[origin_idx]
            train = panel[panel["date"] <= origin]
            actual = daily_total.iloc[origin_idx + 1: origin_idx + 1 + H].sum()
            p10, p50, p90 = forecast_total(train, H, cfg, cfg["seed"], band_mult=band_mult)
            naive = daily_total.iloc[origin_idx] * H                       # single-day carry-forward
            naive28 = daily_total.iloc[max(0, origin_idx - 27):origin_idx + 1].mean() * H  # trailing-28d mean
            results.append(dict(H=H, origin=str(origin.date()), actual=actual,
                                p10=p10, p50=p50, p90=p90,
                                covered=bool(p10 <= actual <= p90),
                                ape_model=abs(p50 - actual) / actual,
                                ape_naive=abs(naive - actual) / actual,
                                ape_naive28=abs(naive28 - actual) / actual))
    df = pd.DataFrame(results)
    print(df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("\n=== SUMMARY ===")
    for H, g in df.groupby("H"):
        print(f"H={H:>2}d  coverage(P10-P90)={g.covered.mean():.0%}  median |%err| "
              f"model={g.ape_model.median():.1%}  naive1d={g.ape_naive.median():.1%}  "
              f"naive28d={g.ape_naive28.median():.1%}")


if __name__ == "__main__":
    main()
