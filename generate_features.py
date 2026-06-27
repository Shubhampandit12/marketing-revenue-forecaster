#!/usr/bin/env python3
"""SCORED entry (step 1): load data/ -> canonical panel -> write features artifact.

Scored-import-allowlist ONLY: numpy/pandas/scipy/scikit-learn/joblib/holidays/pyyaml.
FORBIDDEN here and anywhere reachable from this file: anthropic, streamlit, plotly, jinja2.
"""
from __future__ import annotations
import sys
import argparse
from pathlib import Path
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ctfx import paths, config as C        # noqa: E402
from ctfx.ingest.load import load_panel    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else paths.data_dir()
    work = paths.work_dir(); work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else (work / "features.joblib")

    panel, rep = load_panel(data_dir=data_dir)
    joblib.dump({"panel": panel, "report": rep.to_dict()}, out, protocol=5, compress=3)
    (work / "_reports").mkdir(exist_ok=True)
    import json
    (work / "_reports" / "ingest_report.json").write_text(json.dumps(rep.to_dict(), indent=2, default=str))
    print(f"[generate_features] panel={panel.shape} segments={rep.n_segments} -> {out}")


if __name__ == "__main__":
    main()
