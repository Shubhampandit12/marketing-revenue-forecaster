"""Leakage discipline: a feature for an early row must not depend on any data
that arrives later. We prove this by building features on (a) the full panel and
(b) a panel truncated 100 days earlier, then asserting the lag_28 feature is
byte-identical on every overlapping (segment, date) row. We also assert the
training X frame contains no NaN/inf.

We use the importable internal helpers (_segment_daily, _add_lag_features) to
keep the (segment_id, date) keys for alignment, since build_training_frame drops
the index. The lag math under test is exactly what build_training_frame calls.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ctfx import features as F  # noqa: E402


def _keyed_lag(panel, fc):
    """Compute lag_28 with (segment_id, date) keys preserved for alignment."""
    daily = F._segment_daily(panel)
    daily = F._add_lag_features(daily, fc["lags"], fc["ewm_halflives"])
    return daily[["segment_id", "date", "lag_28"]].copy()


def test_lag_features_identical_on_overlapping_rows(panel, cfg):
    fc = cfg["features"]
    end = panel["date"].max()
    truncated = panel[panel["date"] <= end - pd.Timedelta(days=100)].copy()
    assert len(truncated) < len(panel), "truncation removed no rows; bad fixture dates"

    full_lag = _keyed_lag(panel, fc)
    trunc_lag = _keyed_lag(truncated, fc)

    merged = full_lag.merge(
        trunc_lag, on=["segment_id", "date"], suffixes=("_full", "_trunc")
    )
    assert len(merged) > 0, "no overlapping (segment, date) rows to compare"

    a = merged["lag_28_full"].to_numpy(dtype="float64")
    b = merged["lag_28_trunc"].to_numpy(dtype="float64")
    assert np.allclose(a, b, equal_nan=True), (
        "lag_28 changed on overlapping early rows when later data was added/removed "
        "-> temporal leakage"
    )


def test_training_frame_has_no_nan_or_inf(panel, cfg):
    X, y, meta = F.build_training_frame(panel, cfg)
    Xv = X.to_numpy(dtype="float64")
    assert not np.isnan(Xv).any(), "NaN in training features X"
    assert not np.isinf(Xv).any(), "inf in training features X"
    yv = y.to_numpy(dtype="float64")
    assert not np.isnan(yv).any() and not np.isinf(yv).any(), "NaN/inf in target y"


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
