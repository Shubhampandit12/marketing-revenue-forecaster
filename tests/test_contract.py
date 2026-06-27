"""End-to-end scored contract: `bash run.sh ./data ./pickle/model.pkl <tmp>/preds.csv`
exits 0, writes a CSV that parses, carries the schema columns in declared order,
has p10<=p50<=p90 across rows, and renders nulls as the 'NA' token."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

import pandas as pd  # noqa: E402

from ctfx import config as C  # noqa: E402

REPO_ROOT = conftest.REPO_ROOT


def _run_pipeline(out_path, work_dir):
    """Invoke run.sh end-to-end. Isolated CTFX_WORK_DIR so we don't touch ./build."""
    env = dict(os.environ)
    env["CTFX_WORK_DIR"] = work_dir
    proc = subprocess.run(
        ["bash", "run.sh", "./data", "./pickle/model.pkl", out_path],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    return proc


def test_run_sh_end_to_end_contract():
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "preds.csv")
        work_dir = os.path.join(td, "work")
        proc = _run_pipeline(out_path, work_dir)

        assert proc.returncode == 0, (
            f"run.sh exited {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert os.path.exists(out_path), "predictions.csv was not written"

        # Parses with pandas; keep NA token literal (don't auto-coerce to NaN) so we
        # can assert the explicit null rendering.
        df = pd.read_csv(out_path, keep_default_na=False, na_values=[])
        assert len(df) > 0, "empty predictions.csv"

        # Schema columns, in declared order.
        expected_order = C.schema()["output"]["column_order"]
        assert list(df.columns) == expected_order, (
            f"column order mismatch.\n got: {list(df.columns)}\n want: {expected_order}"
        )

        # Monotone revenue quantiles across all rows.
        p10 = pd.to_numeric(df["revenue_p10"], errors="coerce")
        p50 = pd.to_numeric(df["revenue_p50"], errors="coerce")
        p90 = pd.to_numeric(df["revenue_p90"], errors="coerce")
        assert (p10 <= p50).all(), "revenue_p10 > revenue_p50 in output"
        assert (p50 <= p90).all(), "revenue_p50 > revenue_p90 in output"

        # Nulls render as the explicit 'NA' token (never blank). roas columns are the
        # nullable ones; assert no blank cells and at least one NA appears.
        na_rep = C.schema()["output"].get("na_representation", "NA")
        all_cells = df.astype(str).to_numpy().ravel()
        assert not any(c == "" for c in all_cells), "found a blank cell; nulls must be the NA token"
        roas_cells = df[["roas_p10", "roas_p50", "roas_p90"]].astype(str).to_numpy().ravel()
        assert na_rep in set(roas_cells), (
            f"expected null token '{na_rep}' in roas columns (spend_unknown rows present)"
        )


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
