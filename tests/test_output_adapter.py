"""Output adapter contract: columns in declared order, nulls render as the 'NA'
token (never blank), inf is scrubbed to NA, and a missing required source field
raises OutputContractError."""
from __future__ import annotations

import csv
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ctfx import config as C  # noqa: E402
from ctfx.output_adapter import to_predictions, OutputContractError  # noqa: E402


def _tiny_canonical():
    """A minimal canonical staging frame with every source field the schema needs.

    Row 0: spend_unknown with NULL roas columns (must render as NA).
    Row 1: ok with an injected +inf in a revenue column (must scrub to NA).
    """
    return pd.DataFrame(
        {
            "segment_level": ["channel", "total"],
            "segment_id": ["Email", "ALL"],
            "horizon_days": [30, 30],
            "p10": [1.0, np.inf],          # injected inf -> scrubbed to NA
            "p50": [2.0, 5.0],
            "p90": [3.0, 6.0],
            "roas_p10": [np.nan, 1.0],     # null -> NA token
            "roas_p50": [np.nan, 2.0],
            "roas_p90": [np.nan, 3.0],
            "roas_status": ["spend_unknown", "ok"],
            "calib_method": ["simulate_aggregate", "simulate_aggregate"],
            "eff_sample_size": [5000.0, 5000.0],
            "budget_source": ["budget_file", "budget_file"],
        }
    )


def _schema_order():
    return C.schema()["output"]["column_order"]


def test_columns_match_schema_column_order():
    df = _tiny_canonical()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "preds.csv")
        to_predictions(df, out)
        with open(out, newline="") as f:
            header = next(csv.reader(f))
    assert header == _schema_order()


def test_nulls_render_as_NA_token_not_blank():
    df = _tiny_canonical()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "preds.csv")
        to_predictions(df, out)
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
    # Row 0 had NaN roas columns -> exactly the "NA" token, never an empty string.
    assert rows[0]["roas_p10"] == "NA"
    assert rows[0]["roas_p50"] == "NA"
    assert rows[0]["roas_p90"] == "NA"
    for r in rows:
        for cell in r.values():
            assert cell != "", "null rendered as blank instead of NA token"


def test_injected_inf_is_scrubbed_to_NA():
    df = _tiny_canonical()
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "preds.csv")
        to_predictions(df, out)
        with open(out, newline="") as f:
            raw = f.read()
        with open(out, newline="") as f:
            records = list(csv.reader(f))
        with open(out, newline="") as f:
            rows = list(csv.DictReader(f))
    # The injected +inf in row 1's revenue_p10 must have become the NA token.
    assert rows[1]["revenue_p10"] == "NA"
    # No "inf"/"nan" token appears in any cell (token-level, not naive substring).
    for record in records:
        for cell in record:
            low = cell.strip().lower()
            assert low not in ("inf", "-inf", "+inf", "nan", "-nan"), f"bad token {cell!r}"
    # Belt-and-suspenders: raw text carries no bare inf/nan tokens.
    for tok in ("inf", "nan"):
        assert tok not in raw.lower()


def test_missing_required_source_field_raises():
    df = _tiny_canonical().drop(columns=["p50"])  # revenue_p50 is non-nullable
    try:
        to_predictions(df, os.path.join(tempfile.gettempdir(), "ctfx_should_not_exist.csv"))
    except OutputContractError:
        return
    raise AssertionError("expected OutputContractError on missing required source field 'p50'")


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
