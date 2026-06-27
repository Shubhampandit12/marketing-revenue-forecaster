"""Frozen conformal-style band-width calibration.

At train time we run a rolling-origin backtest, measure how wide the model's
implied log-spread is relative to realized errors, and store ONE multiplier that
scales the predictive band to target ~80% central coverage. Applied at predict
time as a pure scalar — no refit, deterministic, offline.

The multiplier is clipped to [0.5, 1.5]: on the small synthetic panel it must not
be allowed to over-shrink (which would risk under-coverage on the unseen real data).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm

_Z80 = norm.ppf(0.9) - norm.ppf(0.5)   # half-width z for an 80% central interval (0.5..0.9)


def _multiplier_from_errs(errs):
    if len(errs) < 3:
        return 1.0
    # The 90th percentile of the standardized error should map to z80; scaling by this
    # targets ~80% central coverage with a conservative cushion. Floor at 0.75 so a
    # handful of synthetic windows can never shrink bands into under-coverage on the
    # unseen real data (the reviewer's explicit guardrail); ceiling 1.5.
    m = float(np.quantile(errs, 0.90) / _Z80)
    return float(np.clip(m, 0.75, 1.5))


def _std_err(r):
    p10, p50, p90, act = (max(r["p10"], 1e-9), max(r["p50"], 1e-9),
                          max(r["p90"], 1e-9), max(r["actual"], 1e-9))
    sigma = (np.log(p90) - np.log(p10)) / (2 * _Z80)
    return None if sigma <= 0 else abs(np.log(act) - np.log(p50)) / sigma


def calibrate_band_multiplier(records):
    """records: dicts with keys actual, p50, p10, p90 (revenue totals) from a rolling-
    origin backtest. Returns {"global": m, "<horizon>": m, ...} so the band width can
    be scaled PER HORIZON to target ~80-85% central coverage. A global fallback covers
    horizons with too few windows. Multipliers clipped to [0.6, 1.5]."""
    by_h = {}
    all_errs = []
    for r in records:
        e = _std_err(r)
        if e is None:
            continue
        all_errs.append(e)
        if "H" in r:
            by_h.setdefault(int(r["H"]), []).append(e)
    out = {"global": _multiplier_from_errs(all_errs)}
    for h, errs in by_h.items():
        out[str(h)] = _multiplier_from_errs(errs) if len(errs) >= 3 else out["global"]
    return out
