"""W2 — leakage-safe feature engineering, shared by train and predict.

Target is log-space daily revenue. A damped-drift baseline projects the recent
level forward (this is what lets the model extrapolate beyond the training
client's level); the HGBR then learns calendar/segment structure and quantile
spread around that level.

Leakage discipline: every lag/EWM feature for row t uses only data strictly
before t (groupby+shift(1) then roll). Calendar features are date-only (safe).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import holidays as _holidays


# ----- canonical log transform pair (single source; predict + MC import these) -----
def to_log(y):
    return np.log1p(np.clip(np.asarray(y, dtype="float64"), 0, None))


def from_log(z):
    return np.clip(np.expm1(np.asarray(z, dtype="float64")), 0, None)


SEGMENT_KEYS = ["channel", "campaign_type", "campaign"]


def segment_id(df: pd.DataFrame) -> pd.Series:
    return df[SEGMENT_KEYS].astype("string").agg("|".join, axis=1)


@dataclass
class FeatureMeta:
    feature_columns: list = field(default_factory=list)
    segment_id_map: dict = field(default_factory=dict)   # plain dict[str,int], 0 = unknown
    country: str = "US"
    tail_window: int = 56
    damping_phi: float = 0.92
    lags: list = field(default_factory=lambda: [1, 7, 14, 28])
    ewm_halflives: list = field(default_factory=lambda: [7, 28])


def _holiday_features(dates: pd.Series, country: str) -> pd.DataFrame:
    yrs = sorted({d.year for d in dates} | {d.year + 1 for d in dates})
    cal = _holidays.country_holidays(country, years=yrs)
    d = pd.to_datetime(dates)
    is_hol = d.dt.date.map(lambda x: 1.0 if x in cal else 0.0).astype("float64")
    is_bfcm = ((d.dt.month == 11) & (d.dt.day >= 24) & (d.dt.day <= 30)).astype("float64")
    is_dec = (d.dt.month == 12).astype("float64")
    return pd.DataFrame({
        "is_holiday": is_hol.values, "is_bfcm": is_bfcm.values, "is_dec": is_dec.values,
        "dow_sin": np.sin(2 * np.pi * d.dt.dayofweek / 7).values,
        "dow_cos": np.cos(2 * np.pi * d.dt.dayofweek / 7).values,
        "month_sin": np.sin(2 * np.pi * (d.dt.month - 1) / 12).values,
        "month_cos": np.cos(2 * np.pi * (d.dt.month - 1) / 12).values,
        "is_weekend": (d.dt.dayofweek >= 5).astype("float64").values,
    }, index=dates.index)


def _segment_daily(panel: pd.DataFrame) -> pd.DataFrame:
    """Dense daily revenue per segment (fills missing calendar days with 0)."""
    p = panel.copy()
    p["segment_id"] = segment_id(p)
    daily = (p.groupby(["segment_id", "date"], as_index=False)
             .agg(revenue=("revenue", "sum")))
    out = []
    full = pd.date_range(p["date"].min(), p["date"].max(), freq="D")
    keys = (p[["segment_id"] + SEGMENT_KEYS].drop_duplicates("segment_id")
            .set_index("segment_id"))
    for sid, g in daily.groupby("segment_id", sort=True):
        s = g.set_index("date")["revenue"].reindex(full, fill_value=0.0)
        f = pd.DataFrame({"segment_id": sid, "date": full, "revenue": s.values})
        for k in SEGMENT_KEYS:
            f[k] = keys.loc[sid, k]
        out.append(f)
    return pd.concat(out, ignore_index=True)


def _add_lag_features(df: pd.DataFrame, lags, halflives) -> pd.DataFrame:
    df = df.sort_values(["segment_id", "date"]).copy()
    df["y_log"] = to_log(df["revenue"].values)
    g = df.groupby("segment_id")["y_log"]
    for L in lags:
        df[f"lag_{L}"] = g.shift(L)
    shifted = g.shift(1)
    for hl in halflives:
        df[f"ewm_{hl}"] = (shifted.groupby(df["segment_id"])
                           .transform(lambda s: s.ewm(halflife=hl, min_periods=1).mean()))
    df["roll_std_28"] = (shifted.groupby(df["segment_id"])
                         .transform(lambda s: s.rolling(28, min_periods=4).std()))
    return df


def build_training_frame(panel: pd.DataFrame, cfg: dict):
    """Return (X, y, meta). y = daily log-revenue; features leakage-safe."""
    fc = cfg["features"]
    daily = _segment_daily(panel)
    daily = _add_lag_features(daily, fc["lags"], fc["ewm_halflives"])
    hol = _holiday_features(daily["date"], fc["country"])
    daily = pd.concat([daily, hol], axis=1)

    sids = sorted(daily["segment_id"].unique().tolist())
    seg_map = {s: i + 1 for i, s in enumerate(sids)}   # 0 reserved = unknown
    daily["seg_code"] = daily["segment_id"].map(seg_map).fillna(0).astype("int64")

    feat_cols = ([f"lag_{L}" for L in fc["lags"]] +
                 [f"ewm_{hl}" for hl in fc["ewm_halflives"]] +
                 ["roll_std_28", "is_holiday", "is_bfcm", "is_dec",
                  "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend", "seg_code"])
    # require core lag present (drops the warmup head deterministically)
    train = daily.dropna(subset=[f"lag_{max(fc['lags'])}", "ewm_28"]).copy()
    X = train[feat_cols].fillna(0.0).astype("float64").reset_index(drop=True)
    y = train["y_log"].astype("float64").reset_index(drop=True)
    meta = FeatureMeta(feature_columns=feat_cols, segment_id_map=seg_map,
                       country=fc["country"], tail_window=fc["tail_window"],
                       damping_phi=fc["damping_phi"], lags=fc["lags"],
                       ewm_halflives=fc["ewm_halflives"])
    return X, y, meta


def compute_damped_drift_baseline(seg_rev_tail: np.ndarray, horizon: int, phi: float,
                                  recent_window: int = 14, max_daily_growth: float = 0.02):
    """Project the per-day EXPECTED revenue (mean) level forward, then return it in
    LOG space for the model spread to wrap around.

    Works in revenue space so it is robust to intermittent/zero-inflated segments:
    the mean of recent daily revenue is the right per-day expectation for a horizon
    SUM (summing medians of a zero-inflated series badly understates the total).

    Horizon-aware level: a SHORT horizon should track the most recent weeks, while a
    LONG horizon should lean on the steadier long-run mean. We blend a responsive
    recent-window mean with the long recency-weighted mean using a weight that decays
    with the horizon (w~0.8 at 30d -> ~0 by 90d). A robust Theil-Sen slope on the log
    tail gives the (damped, bounded) drift. Stateless — recomputed from the segment's
    own recent tail at predict time; no per-segment state is stored in the pickle.
    """
    from scipy.stats import theilslopes

    tail = np.asarray(seg_rev_tail, dtype="float64")
    tail = tail[np.isfinite(tail)]
    if tail.size == 0:
        return np.full(horizon, np.log1p(0.0))

    # long-run recency-weighted mean (steady level for long horizons)
    w = 0.97 ** np.arange(tail.size)[::-1]
    long_level = float(np.sum(tail * w) / np.sum(w))
    # responsive recent level (last `recent_window` days) for short horizons
    recent_level = float(tail[-min(recent_window, tail.size):].mean())
    # horizon-decaying blend weight: ~0.8 at 30d, ~0.4 at 60d, ~0 at 90d
    hw = float(np.clip(1.0 - (horizon - 30.0) / 60.0, 0.0, 0.8))
    level = hw * recent_level + (1.0 - hw) * long_level

    # robust drift: Theil-Sen slope of the log tail (per-day), damped & bounded
    if tail.size >= 8:
        logt = np.log1p(np.clip(tail, 0.0, None))
        slope, *_ = theilslopes(logt, np.arange(tail.size))
        daily_growth = float(np.clip(np.expm1(slope), -max_daily_growth, max_daily_growth))
    else:
        daily_growth = 0.0
    h = np.arange(1, horizon + 1)
    damp = np.cumsum(phi ** h)
    level_path = level * (1.0 + daily_growth) ** damp
    return np.log1p(np.clip(level_path, 0.0, None))


def build_inference_frame(panel: pd.DataFrame, horizon: int, meta: FeatureMeta, cfg: dict):
    """Future rows: one per (segment, future-day). Lag/EWM features are filled by
    the projected baseline level (recomputed from each segment's own tail)."""
    fc = cfg["features"]
    daily = _segment_daily(panel)
    daily = daily.sort_values(["segment_id", "date"])
    origin = daily["date"].max()
    future_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")

    rows = []
    baselines = {}
    for sid, g in daily.groupby("segment_id", sort=True):
        tail_rev = g["revenue"].values[-fc["tail_window"]:]
        base = compute_damped_drift_baseline(
            tail_rev, horizon, fc["damping_phi"],
            recent_window=fc.get("recent_window", 14),
            max_daily_growth=fc.get("max_daily_growth", 0.02))
        baselines[sid] = base
        keys = g.iloc[-1]
        for i, fd in enumerate(future_dates):
            rows.append({"segment_id": sid, "date": fd,
                         "channel": keys["channel"], "campaign_type": keys["campaign_type"],
                         "campaign": keys["campaign"], "lead_time": i + 1,
                         "_base_log": base[i]})
    fdf = pd.DataFrame(rows)
    hol = _holiday_features(fdf["date"], fc["country"])
    fdf = pd.concat([fdf, hol], axis=1)
    # lag/ewm features approximated by the projected level (carries extrapolation)
    for L in fc["lags"]:
        fdf[f"lag_{L}"] = fdf["_base_log"]
    for hl in fc["ewm_halflives"]:
        fdf[f"ewm_{hl}"] = fdf["_base_log"]
    fdf["roll_std_28"] = 0.0
    fdf["seg_code"] = fdf["segment_id"].map(meta.segment_id_map).fillna(0).astype("int64")
    X = fdf[meta.feature_columns].fillna(0.0).astype("float64")
    return X, fdf, baselines
