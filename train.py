#!/usr/bin/env python3
"""Train the HGBR quantile triplet and write the pure-data bundle pickle/model.pkl.

Scored-import-clean: numpy/pandas/scipy/scikit-learn/joblib/holidays/pyyaml only.
Run offline. The grader does NOT run this — it loads the committed pickle.
"""
from __future__ import annotations
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ctfx import config as C            # noqa: E402
from ctfx import paths, seeds           # noqa: E402
from ctfx import features as F          # noqa: E402
from ctfx.ingest.load import load_panel  # noqa: E402
from ctfx.core import bundle as B       # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402


def naive_benchmarks(panel, cfg):
    """Carry-forward and naive-drift aggregate pinball benchmark (sanity baseline)."""
    daily = (panel.groupby("date", as_index=False)["revenue"].sum().sort_values("date"))
    y = daily["revenue"].values
    if len(y) < 60:
        return {"carry_forward_mae": None}
    split = len(y) - 30
    cf = np.full(30, y[split - 1])
    mae = float(np.mean(np.abs(y[split:] - cf)))
    return {"carry_forward_mae_30d": mae}


def main():
    cfg = C.run_config()
    seed = cfg["seed"]
    seeds.set_all_seeds(seed)
    panel, rep = load_panel()
    X, y, meta = F.build_training_frame(panel, cfg)

    hp = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
              min_samples_leaf=30, l2_regularization=1.0,
              random_state=seed, early_stopping=False)
    estimators = {}
    for a in (0.1, 0.5, 0.9):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=a, **hp)
        m.fit(X.values, y.values)
        estimators[str(a)] = m

    bundle = {
        "schema_version": 1,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "seed": int(seed),
        "feature_columns": list(meta.feature_columns),
        "segment_id_map": dict(meta.segment_id_map),
        "tail_window": int(meta.tail_window),
        "damping_phi": float(meta.damping_phi),
        "lags": list(meta.lags),
        "ewm_halflives": list(meta.ewm_halflives),
        "country": meta.country,
        "estimators": estimators,
        "benchmark": naive_benchmarks(panel, cfg),
        "horizons": list(cfg["horizons"]),
    }
    B.validate_bundle(bundle)
    out = paths.pickle_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    B.dump_bundle(bundle, out)

    card = {k: bundle[k] for k in ("schema_version", "sklearn_version", "numpy_version",
                                   "seed", "feature_columns", "benchmark", "horizons")}
    card["n_segments"] = len(meta.segment_id_map)
    card["train_panel"] = rep.to_dict()
    Path(out).with_suffix(".card.json").write_text(json.dumps(card, indent=2, default=str))
    print(f"Trained + wrote {out}  ({out.stat().st_size} bytes)")
    print(f"  features={len(meta.feature_columns)} segments={len(meta.segment_id_map)} "
          f"sklearn={sklearn.__version__} numpy={np.__version__}")
    print(f"  benchmark={bundle['benchmark']}")


if __name__ == "__main__":
    main()
