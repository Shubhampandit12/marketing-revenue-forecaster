#!/usr/bin/env python3
"""SCORED entry (step 2): load features artifact + pickled bundle -> predictions.csv.

Scored-import-allowlist ONLY: numpy/pandas/scipy/scikit-learn/joblib/holidays/pyyaml.
FORBIDDEN here and transitively: anthropic, streamlit, plotly, jinja2. Zero network.
"""
from __future__ import annotations
import sys
import argparse
from pathlib import Path
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ctfx import paths, config as C, seeds        # noqa: E402
from ctfx.core import bundle as B                 # noqa: E402
from ctfx.predict_core import predict             # noqa: E402
from ctfx.output_adapter import to_predictions    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = C.run_config()
    seeds.set_all_seeds(cfg["seed"])

    feats = Path(args.features) if args.features else (paths.work_dir() / "features.joblib")
    model_path = Path(args.model) if args.model else paths.pickle_path()
    data_dir = Path(args.data_dir) if args.data_dir else paths.data_dir()
    out_path = Path(args.output) if args.output else paths.output_path()

    panel = joblib.load(feats)["panel"]
    bundle = B.load_bundle(model_path)
    staging = predict(panel, bundle, data_dir, cfg)
    written = to_predictions(staging, out_path)
    print(f"[predict] {len(staging)} rows -> {written}")


if __name__ == "__main__":
    main()
