"""Prediction invariants: revenue quantiles are monotone (p10<=p50<=p90) on EVERY
row; where roas_status=='ok' the ROAS triplet is monotone; no inf/NaN in the
revenue p-columns; and all five segment levels are present."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

import numpy as np  # noqa: E402

from ctfx.ingest.roas import OK  # noqa: E402

EXPECTED_LEVELS = {"campaign", "campaign_type", "channel", "total", "blended"}


def test_revenue_quantiles_monotone_every_row(staging):
    p10 = staging["p10"].to_numpy(dtype="float64")
    p50 = staging["p50"].to_numpy(dtype="float64")
    p90 = staging["p90"].to_numpy(dtype="float64")
    assert (p10 <= p50).all(), "p10 > p50 on some row"
    assert (p50 <= p90).all(), "p50 > p90 on some row"


def test_roas_quantiles_monotone_where_ok(staging):
    ok = staging[staging["roas_status"] == OK]
    assert len(ok) > 0, "no roas_status=='ok' rows to validate (expected with budget fixture)"
    r10 = ok["roas_p10"].to_numpy(dtype="float64")
    r50 = ok["roas_p50"].to_numpy(dtype="float64")
    r90 = ok["roas_p90"].to_numpy(dtype="float64")
    assert np.isfinite(r10).all() and np.isfinite(r50).all() and np.isfinite(r90).all(), (
        "ok roas rows must have finite quantiles"
    )
    assert (r10 <= r50).all(), "roas_p10 > roas_p50 on an ok row"
    assert (r50 <= r90).all(), "roas_p50 > roas_p90 on an ok row"


def test_no_inf_or_nan_in_revenue_pcolumns(staging):
    rev = staging[["p10", "p50", "p90"]].to_numpy(dtype="float64")
    assert not np.isinf(rev).any(), "inf in revenue p-columns"
    assert not np.isnan(rev).any(), "NaN in revenue p-columns"


def test_all_segment_levels_present(staging):
    levels = set(staging["segment_level"].unique().tolist())
    missing = EXPECTED_LEVELS - levels
    assert not missing, f"missing segment levels: {sorted(missing)}"


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
