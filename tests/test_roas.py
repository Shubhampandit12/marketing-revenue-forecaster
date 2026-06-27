"""ROAS primitive: never inf/NaN-from-0/0; correct (value, status) per case;
blended_roas masks numerator and denominator identically."""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402  (also bootstraps sys.path for `import ctfx`)

import numpy as np  # noqa: E402

from ctfx.ingest.roas import (  # noqa: E402
    roas,
    blended_roas,
    OK,
    SPEND_UNKNOWN,
    ZERO_SPEND,
    NO_REVENUE,
)


def test_positive_spend_returns_ok():
    value, status = roas(100.0, 50.0)
    assert status == OK
    assert value == 2.0
    assert math.isfinite(value)


def test_zero_spend_returns_null_zero_spend():
    value, status = roas(100.0, 0.0)
    assert status == ZERO_SPEND
    assert math.isnan(value)          # null, NOT inf from 100/0
    assert not math.isinf(value)


def test_zero_over_zero_is_zero_spend_not_nan_division():
    # 0 revenue, 0 spend must be classed as zero_spend with a clean NaN, never 0/0 inf.
    value, status = roas(0.0, 0.0)
    assert status == ZERO_SPEND
    assert math.isnan(value)
    assert not math.isinf(value)


def test_unknown_spend_returns_null_spend_unknown():
    for bad in (np.nan, np.inf, -np.inf):
        value, status = roas(100.0, bad)
        assert status == SPEND_UNKNOWN
        assert math.isnan(value)
        assert not math.isinf(value)


def test_no_revenue_with_finite_spend():
    value, status = roas(np.nan, 50.0)
    assert status == NO_REVENUE
    assert math.isnan(value)


def test_vectorized_never_inf_or_nan_division():
    rev = np.array([100.0, 0.0, 50.0, 10.0, np.nan])
    spend = np.array([50.0, 0.0, np.nan, -np.inf, 5.0])
    values, statuses = roas(rev, spend)
    # No +/-inf anywhere.
    assert not np.isinf(values).any()
    # ok rows are finite; the rest are NaN (null), never inf.
    ok_mask = statuses == OK
    assert np.isfinite(values[ok_mask]).all()
    assert np.isnan(values[~ok_mask]).all()
    assert values[0] == 2.0 and statuses[0] == OK
    assert statuses[1] == ZERO_SPEND
    assert statuses[2] == SPEND_UNKNOWN     # spend NaN
    assert statuses[3] == SPEND_UNKNOWN     # spend -inf
    assert statuses[4] == NO_REVENUE        # rev NaN, spend finite


def test_blended_masks_numerator_and_denominator_identically():
    # 2 draws x 3 channels. Only channels 0 and 1 are "known"; channel 2 (huge
    # revenue, unknown spend) must be excluded from BOTH sums.
    rev = np.array([[10.0, 20.0, 9999.0],
                    [12.0, 22.0, 9999.0]])
    spend = np.array([5.0, 10.0, np.nan])
    mask = np.array([True, True, False])
    values, status = blended_roas(rev, spend, mask)
    assert status == OK
    # numerator uses only masked channels (10+20)/(5+10)=2.0 ; (12+22)/15
    expected = np.array([(10.0 + 20.0) / 15.0, (12.0 + 22.0) / 15.0])
    assert np.allclose(values, expected)
    assert np.isfinite(values).all()


def test_blended_zero_total_spend_is_zero_spend():
    rev = np.array([[10.0, 20.0], [12.0, 22.0]])
    spend = np.array([0.0, 0.0])
    mask = np.array([True, True])
    values, status = blended_roas(rev, spend, mask)
    assert status == ZERO_SPEND
    assert np.isnan(values).all()
    assert not np.isinf(values).any()


def test_blended_no_known_channel_is_spend_unknown():
    rev = np.array([[10.0, 20.0], [12.0, 22.0]])
    spend = np.array([5.0, 10.0])
    mask = np.array([False, False])
    values, status = blended_roas(rev, spend, mask)
    assert status == SPEND_UNKNOWN
    assert np.isnan(values).all()


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
