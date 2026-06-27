"""W5 — decision layer: ranked, uncertainty-aware budget-reallocation recommendation
vs a do-nothing baseline. Demo/analysis path (not on the scored predictions.csv path,
but pure offline numpy — safe to call anywhere).

Holds total budget fixed; proposes shifting a step of spend from the lowest- to the
highest- marginal-response channel; scores each candidate with COMMON RANDOM NUMBERS
against do-nothing and reports the probability it underperforms (decision_risk).
"""
from __future__ import annotations
import numpy as np

from . import saturation as S


def _channel_panels(panel):
    """Per-channel (spend, revenue) period arrays for curve fitting. Uses weekly sums
    to get a few distinct spend levels."""
    p = panel.copy()
    p["week"] = p["date"].dt.to_period("W").dt.start_time
    g = p.groupby(["channel", "week"], as_index=False).agg(spend=("spend", "sum"),
                                                            revenue=("revenue", "sum"))
    return {ch: (d["spend"].values, d["revenue"].values) for ch, d in g.groupby("channel")}


def build_recommendation(panel, channel_revenue_draws, spend_by_channel, cfg):
    """channel_revenue_draws: {channel: ndarray(n_draws,)} horizon revenue draws.
    spend_by_channel: {channel: planned spend}. Returns ranked list of dict records.
    """
    dcfg = cfg["decision"]
    curves = {ch: S.fit_channel_curve(sp, rev, cfg)
              for ch, (sp, rev) in _channel_panels(panel).items()}
    channels = [c for c in spend_by_channel
                if spend_by_channel.get(c) and np.isfinite(spend_by_channel[c]) and spend_by_channel[c] > 0
                and c in channel_revenue_draws]
    if len(channels) < 2:
        return [{"label": "do_nothing", "reason": "fewer than two spend-bearing channels",
                 "recommended": True}]

    base_total_draws = sum(channel_revenue_draws[c] for c in channels)
    base_p50 = float(np.median(base_total_draws))
    step = dcfg["reallocation_step"]
    records = []
    # marginal slope ranking
    marg = {}
    for c in channels:
        s0 = spend_by_channel[c]
        v0 = S.response_value(curves[c], s0); v1 = S.response_value(curves[c], s0 * 1.1)
        marg[c] = (v1 - v0) if np.isfinite(v0) and np.isfinite(v1) else 0.0
    ranked = sorted(channels, key=lambda c: marg[c])
    donors, receivers = ranked[:len(ranked) // 2 or 1], ranked[::-1][:len(ranked) // 2 or 1]

    for src in donors:
        for dst in receivers:
            if src == dst:
                continue
            shift = spend_by_channel[src] * step
            new_spend = dict(spend_by_channel)
            new_spend[src] -= shift
            new_spend[dst] += shift
            # apply multipliers to the SAME draws (common random numbers)
            new_draws = np.zeros_like(base_total_draws)
            statuses = {}
            refused = False
            for c in channels:
                m, st = S.budget_multiplier(curves[c], spend_by_channel[c], new_spend[c], cfg)
                statuses[c] = st
                if st == "extrapolation_refused":
                    refused = True
                new_draws = new_draws + channel_revenue_draws[c] * m
            diff = new_draws - base_total_draws
            risk = float(np.mean(diff < 0))
            uplift = float(np.median(new_draws) - base_p50)
            label = ("refused_extrapolation" if refused else
                     "recommended" if risk <= dcfg["max_acceptable_risk"] and uplift > 0 else
                     "not_recommended")
            records.append({
                "move": f"shift {step:.0%} (${shift:,.0f}) {src} -> {dst}",
                "src": src, "dst": dst, "shift": shift,
                "expected_uplift_p50": uplift,
                "new_total_p10": float(np.quantile(new_draws, 0.1)),
                "new_total_p50": float(np.quantile(new_draws, 0.5)),
                "new_total_p90": float(np.quantile(new_draws, 0.9)),
                "decision_risk": risk, "label": label,
            })
    records.sort(key=lambda r: (r["label"] != "recommended", -r["expected_uplift_p50"]))
    best = records[0] if records and records[0]["label"] == "recommended" else None
    if best is None:
        records.insert(0, {"label": "do_nothing", "recommended": True,
                           "reason": "no reallocation beats do-nothing within the risk threshold",
                           "base_total_p50": base_p50})
    return records
