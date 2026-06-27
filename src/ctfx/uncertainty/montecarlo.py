"""W4 — simulate-then-aggregate uncertainty engine (horizon-total formulation).

For each segment and horizon H we have a point total (sum of daily P50) and a
relative uncertainty derived from the model's daily quantile spread. We draw
correlated, MEAN-PRESERVING lognormal horizon totals across segments (one-factor
cross-segment correlation), sum draws within parents BEFORE quantiling (so
channel/type/total bands are coherent), and read P10/P50/P90 off the SUM
distribution. ROAS is computed per-draw against the supplied spend.

The horizon log-sigma combines:
  * a systematic component sigma_sys (constant, optionally growing slightly with
    horizon) — does NOT wash out with aggregation, so bands stay honest and widen
    with horizon; and
  * an idiosyncratic component sigma_day / sqrt(H_eff), where H_eff discounts for
    AR(1) autocorrelation — shrinks as the window lengthens.
This avoids the multiplicative explosion of compounding H independent daily
lognormals and keeps intervals calibrated.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm

_Z10, _Z90 = norm.ppf(0.1), norm.ppf(0.9)
_SIGMA_DAY_CAP = 0.8       # cap daily log-spread (zero-inflated segments)
_SIGMA_SYS_BASE = 0.12     # systematic relative uncertainty at 30d
_SIGMA_FLOOR = 0.03


def _daily_log_sigma(p10, p50, p90, eps):
    p10 = np.clip(p10, eps, None); p50 = np.clip(p50, eps, None); p90 = np.clip(p90, eps, None)
    s = (np.log(p90) - np.log(p10)) / (_Z90 - _Z10)
    s = np.clip(s, 0.0, _SIGMA_DAY_CAP)
    return float(np.median(s))


def build_correlation(n_seg, loading, lam):
    """Shrunk one-factor correlation -> repaired-PD -> Cholesky factor L."""
    if n_seg == 1:
        return np.array([[1.0]])
    b = np.full((n_seg, 1), float(loading))
    R = b @ b.T
    np.fill_diagonal(R, 1.0)
    R = (1 - lam) * R + lam * np.eye(n_seg)
    w, V = np.linalg.eigh(R)
    w = np.clip(w, 1e-8, None)
    R = (V * w) @ V.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(R)
        return np.linalg.cholesky((V * np.clip(w, 1e-8, None)) @ V.T + 1e-9 * np.eye(n_seg))


def run(forecast_frame, *, horizons, n_draws, cfg, seed, segment_spend=None):
    import pandas as pd
    from ..ingest import roas as _roas

    u = cfg["uncertainty"]
    eps = u["eps"]
    phi = u["ar1_phi_cap"]
    seg_ids = sorted(forecast_frame["segment_id"].unique().tolist())
    n_seg = len(seg_ids)

    ss = np.random.SeedSequence(seed)
    L = build_correlation(n_seg, u["corr_factor_loading"], u["corr_shrinkage_lambda"])

    meta_rows, daily_p50, daily_sig = {}, {}, {}
    for sid in seg_ids:
        sub = forecast_frame[forecast_frame["segment_id"] == sid].sort_values("lead_time")
        daily_p50[sid] = sub["p50"].to_numpy(dtype="float64")
        daily_sig[sid] = _daily_log_sigma(sub["p10"].to_numpy(), sub["p50"].to_numpy(),
                                           sub["p90"].to_numpy(), eps)
        r0 = sub.iloc[0]
        meta_rows[sid] = (r0["channel"], r0["campaign_type"], r0["campaign"])
    seg_index = {sid: i for i, sid in enumerate(seg_ids)}

    out = []

    def emit(level, label, cum_draws, spend=None):
        q = np.sort(np.quantile(cum_draws, [0.1, 0.5, 0.9]))
        row = dict(segment_level=level, segment_id=label, horizon_days=h,
                   p10=q[0], p50=q[1], p90=q[2],
                   roas_p10=np.nan, roas_p50=np.nan, roas_p90=np.nan,
                   roas_status=_roas.SPEND_UNKNOWN)
        if spend is not None and np.isfinite(spend) and spend > 0:
            rq = np.sort(np.quantile(cum_draws / spend, [0.1, 0.5, 0.9]))
            row.update(roas_p10=rq[0], roas_p50=rq[1], roas_p90=rq[2], roas_status=_roas.OK)
        elif spend is not None and np.isfinite(spend) and spend == 0:
            row["roas_status"] = _roas.ZERO_SPEND
        out.append(row)

    band_cfg = u.get("band_multiplier", 1.0)              # frozen conformal width scaler (scalar or {h:m,'global':m})
    w_common = float(u.get("corr_variance_share", 0.4))   # share of variance from common factor

    def _band_for(h):
        if isinstance(band_cfg, dict):
            return float(band_cfg.get(str(h), band_cfg.get("global", 1.0)))
        return float(band_cfg)
    # spawn ONE child stream PER horizon up front so 30/60/90 draw independent noise
    horizon_seeds = {hh: sd for hh, sd in zip(horizons, ss.spawn(len(horizons)))}

    def _spend_for(h):
        """segment_spend may be a flat {(level,name):spend} dict applied to all
        horizons, or a {horizon: {...}} mapping. Returns the dict for horizon h."""
        if not segment_spend:
            return {}
        if h in segment_spend and isinstance(segment_spend[h], dict):
            return segment_spend[h]
        return segment_spend

    for h in horizons:
        spend_h = _spend_for(h)
        band_mult = _band_for(h)
        rng_h = np.random.default_rng(horizon_seeds[h])
        common = rng_h.standard_normal(n_draws)
        idio = rng_h.standard_normal((n_draws, n_seg)) @ L.T   # (draws, seg) correlated

        # Effective independent days for the SUM under AR(1): exact variance-of-sum
        # deflation. Var(sum)=sigma_d^2*[H+2*sum_k(H-k)phi^k]; H_eff = H^2/that bracket.
        # phi here is a realistic residual autocorrelation, NOT the persistence cap.
        k = np.arange(1, h)
        bracket = h + 2.0 * np.sum((h - k) * phi ** k)
        h_eff = max(1.0, h * h / bracket)
        sigma_sys = _SIGMA_SYS_BASE * np.sqrt(h / 30.0)        # grows mildly with horizon

        leaf_draws = np.zeros((n_draws, n_seg))
        for sid in seg_ids:
            kk = seg_index[sid]
            point = float(np.sum(daily_p50[sid][:h]))
            sigma_idio = daily_sig[sid] / np.sqrt(h_eff)
            s = float(np.sqrt(max(_SIGMA_FLOOR, sigma_sys) ** 2 + sigma_idio ** 2)) * band_mult
            # mean-preserving lognormal; w_common = variance share from the common factor
            z = np.sqrt(1 - w_common) * idio[:, kk] + np.sqrt(w_common) * common
            leaf_draws[:, kk] = point * np.exp(s * z - 0.5 * s ** 2)

        # leaf (campaign)
        for sid in seg_ids:
            emit("campaign", sid, leaf_draws[:, seg_index[sid]], spend=None)

        # channel — sum child draws before quantiling (coherent)
        ch_idx, ct_idx = {}, {}
        for sid in seg_ids:
            ch_idx.setdefault(meta_rows[sid][0], []).append(seg_index[sid])
            ct_idx.setdefault(meta_rows[sid][1], []).append(seg_index[sid])
        channel_cum = {}
        for ch, idxs in ch_idx.items():
            cc = leaf_draws[:, idxs].sum(axis=1)
            channel_cum[ch] = cc
            emit("channel", ch, cc, spend=spend_h.get(("channel", ch)))
        for ct, idxs in ct_idx.items():
            emit("campaign_type", ct, leaf_draws[:, idxs].sum(axis=1), spend=None)

        total_cum = leaf_draws.sum(axis=1)
        emit("total", "ALL", total_cum, spend=None)

        if spend_h:
            known = [ch for ch in channel_cum
                     if (spend_h.get(("channel", ch)) or 0) and
                     np.isfinite(spend_h.get(("channel", ch))) and
                     spend_h.get(("channel", ch)) > 0]
            if known:
                rev_stack = np.vstack([channel_cum[ch] for ch in known]).T
                spend_vec = np.array([spend_h[("channel", ch)] for ch in known])
                bvals, bstat = _roas.blended_roas(rev_stack, spend_vec, np.ones(len(known), bool))
                rev_q = np.sort(np.quantile(rev_stack.sum(axis=1), [0.1, 0.5, 0.9]))
                rq = np.sort(np.quantile(bvals, [0.1, 0.5, 0.9]))
                out.append(dict(segment_level="blended", segment_id="BLENDED", horizon_days=h,
                                p10=rev_q[0], p50=rev_q[1], p90=rev_q[2],
                                roas_p10=rq[0], roas_p50=rq[1], roas_p90=rq[2], roas_status=bstat))

    res = pd.DataFrame(out)
    for a, b, c in [("p10", "p50", "p90"), ("roas_p10", "roas_p50", "roas_p90")]:
        trip = np.array(res[[a, b, c]].to_numpy(), dtype="float64", copy=True)
        finite = np.isfinite(trip).all(axis=1)
        trip[finite] = np.sort(trip[finite], axis=1)
        res[[a, b, c]] = trip
    assert not np.isinf(res[["p10", "p50", "p90"]].to_numpy()).any(), "inf in revenue output"
    return res.sort_values(["segment_level", "segment_id", "horizon_days"]).reset_index(drop=True)
