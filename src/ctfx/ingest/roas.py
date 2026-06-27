"""The single spend-safe ROAS primitive. Imported by W4 (uncertainty) and the
demo layer alike — never duplicate this math.

Guarantees: never returns +/-inf and never NaN-from-0/0. Returns (value, status)
where status is from a frozen enum.
"""
from __future__ import annotations
import numpy as np

# Frozen status enum
OK = "ok"
SPEND_UNKNOWN = "spend_unknown"
ZERO_SPEND = "zero_spend"
NO_REVENUE = "no_revenue"


def roas(revenue, spend):
    """Vectorized ROAS. Inputs broadcast; returns (values float64, status object array)."""
    rev = np.asarray(revenue, dtype="float64")
    sp = np.asarray(spend, dtype="float64")
    rev, sp = np.broadcast_arrays(rev, sp)
    value = np.full(rev.shape, np.nan, dtype="float64")
    status = np.full(rev.shape, SPEND_UNKNOWN, dtype=object)

    spend_unknown = ~np.isfinite(sp)
    rev_unknown = ~np.isfinite(rev)
    zero_spend = np.isfinite(sp) & (sp == 0.0)
    good = np.isfinite(sp) & (sp > 0.0) & np.isfinite(rev)

    status[spend_unknown] = SPEND_UNKNOWN
    status[~spend_unknown & rev_unknown] = NO_REVENUE
    status[~spend_unknown & ~rev_unknown & zero_spend] = ZERO_SPEND
    status[good] = OK
    with np.errstate(divide="ignore", invalid="ignore"):
        value[good] = rev[good] / sp[good]

    if value.ndim == 0:
        return float(value), str(status)
    return value, status


def blended_roas(revenue_draws, spend_by_channel, known_mask):
    """Blended ROAS per draw over channels with known spend (identical mask on
    numerator and denominator).

    revenue_draws: (n_draws, n_channels); spend_by_channel: (n_channels,);
    known_mask: (n_channels,) bool. Returns (values (n_draws,), status scalar).
    """
    rev = np.asarray(revenue_draws, dtype="float64")
    sp = np.asarray(spend_by_channel, dtype="float64")
    mask = np.asarray(known_mask, dtype=bool)
    total_spend = sp[mask].sum() if mask.any() else 0.0
    if not mask.any() or not np.isfinite(total_spend):
        return np.full(rev.shape[0], np.nan), SPEND_UNKNOWN
    if total_spend == 0.0:
        return np.full(rev.shape[0], np.nan), ZERO_SPEND
    num = rev[:, mask].sum(axis=1)
    return num / total_spend, OK
