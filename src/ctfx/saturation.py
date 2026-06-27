"""W5 — per-channel spend->revenue saturation curves + budget what-if multipliers.

Fits a concave Michaelis-Menten response from the channel's own history when spend
is identifiable; otherwise falls back to log-linear or flat with an explicit status.
Hard-refuses extrapolation beyond a multiple of the client's historical max spend.

Stateless: recomputed from the test client's history at call time. No curve params
are stored in the pickle.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import curve_fit


def _mm(s, vmax, k):
    return vmax * s / (k + s)


def fit_channel_curve(spend, revenue, cfg):
    """Return dict(form, params, identifiability, max_spend). spend/revenue are
    per-period arrays for ONE channel."""
    g = cfg["budget"]
    spend = np.asarray(spend, dtype="float64")
    revenue = np.asarray(revenue, dtype="float64")
    ok = np.isfinite(spend) & np.isfinite(revenue) & (spend > 0)
    spend, revenue = spend[ok], revenue[ok]
    res = {"form": "flat", "params": {}, "identifiability": "insufficient_data",
           "max_spend": float(spend.max()) if spend.size else 0.0}
    if spend.size < g["min_spend_levels"]:
        return res
    cv = spend.std() / max(spend.mean(), 1e-9)
    if cv < g["cv_threshold"]:
        # not enough spend variation to identify curvature -> log-linear
        A = np.vstack([np.log(spend), np.ones_like(spend)]).T
        coef, *_ = np.linalg.lstsq(A, revenue, rcond=None)
        res.update(form="log_linear", params={"b": float(coef[0]), "a": float(coef[1])},
                   identifiability="low_variation_fallback")
        return res
    try:
        p0 = [revenue.max() * 1.5, np.median(spend)]
        popt, _ = curve_fit(_mm, spend, revenue, p0=p0,
                            bounds=([0, 1e-6], [np.inf, np.inf]), maxfev=5000)
        res.update(form="michaelis_menten", params={"vmax": float(popt[0]), "k": float(popt[1])},
                   identifiability="identified")
    except Exception:
        res.update(form="log_linear", identifiability="fit_failed_fallback",
                   params={"b": float(np.polyfit(np.log(spend), revenue, 1)[0]),
                           "a": float(np.polyfit(np.log(spend), revenue, 1)[1])})
    return res


def response_value(curve, spend):
    spend = max(float(spend), 1e-9)
    if curve["form"] == "michaelis_menten":
        return _mm(spend, curve["params"]["vmax"], curve["params"]["k"])
    if curve["form"] == "log_linear":
        return curve["params"]["a"] + curve["params"]["b"] * np.log(spend)
    return np.nan  # flat -> no spend response


def budget_multiplier(curve, baseline_spend, target_spend, cfg):
    """Revenue multiplier from changing spend baseline->target, with extrapolation
    refusal. Returns (multiplier, status)."""
    g = cfg["budget"]
    cap = g["max_multiplier"] * max(curve["max_spend"], 1e-9)
    refused = target_spend > cap
    eff_target = min(target_spend, cap)
    if curve["form"] == "flat" or not np.isfinite(response_value(curve, baseline_spend)):
        return 1.0, ("flat_no_response" if not refused else "extrapolation_refused")
    base_v = response_value(curve, baseline_spend)
    targ_v = response_value(curve, eff_target)
    if not np.isfinite(base_v) or base_v <= 0:
        return 1.0, "undefined_baseline"
    mult = float(np.clip(targ_v / base_v, 0.0, 5.0))
    status = "extrapolation_refused" if refused else ("ok" if abs(eff_target - baseline_spend) > 1e-9 else "unchanged")
    return mult, status
