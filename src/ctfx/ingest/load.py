"""W1 — ingestion, validation, reconciliation.

Turns an arbitrary data/ drop into ONE canonical daily panel:
    date, channel, campaign_type, campaign, revenue, sessions, conversions,
    spend, roas, roas_status, is_allocated, spend_tier
Deterministic and offline. Shopify net revenue is the truth for daily totals;
GA4 provides the per-channel attribution shares.
"""
from __future__ import annotations
import re
import glob
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

from .. import config as _config
from .. import paths
from . import roas as _roas


class IngestError(ValueError):
    pass


# ----------------------------- helpers ------------------------------------
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _build_alias_lookup(alias_block: dict) -> dict:
    """canonical <- {normalized alias: canonical}."""
    lut = {}
    for canon, aliases in alias_block.items():
        lut[_norm(canon)] = canon
        for a in aliases:
            lut[_norm(a)] = canon
    return lut


def _find_header_row(path: Path, expected_norm: set, max_scan: int = 50) -> int:
    """Return the 0-based line index whose normalized cells best match expected aliases.
    Robust to GA4 comment/metadata preamble of arbitrary length (no fixed skiprows)."""
    best_idx, best_hits = 0, -1
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= max_scan:
                break
            if line.lstrip().startswith("#"):
                continue
            cells = {_norm(c) for c in line.rstrip("\n").split(",")}
            hits = len(cells & expected_norm)
            if hits > best_hits:
                best_hits, best_idx = hits, i
    return best_idx


def _rename_to_canonical(df: pd.DataFrame, alias_block: dict) -> pd.DataFrame:
    lut = _build_alias_lookup(alias_block)
    mapping = {}
    for col in df.columns:
        canon = lut.get(_norm(col))
        if canon:
            mapping[col] = canon
    return df.rename(columns=mapping)


# ----------------------------- classify -----------------------------------
def _signature(path: Path) -> set:
    schema = _config.schema()["inputs"]
    sigs = {role: {_norm(a) for al in blk["aliases"].values() for a in al}
            for role, blk in schema.items()}
    hdr_idx = _find_header_row(path, set().union(*sigs.values()))
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i == hdr_idx:
                return {_norm(c) for c in line.rstrip("\n").split(",")}
    return set()


def classify_files(data_dir: Path) -> dict:
    """Return {role: [paths]} for ga4/shopify/budget; unknown files are skipped."""
    schema = _config.schema()["inputs"]
    discriminators = {
        "ga4": {_norm("source_medium"), _norm("source / medium"), _norm("sessions")},
        "shopify": {_norm("created_at"), _norm("financial_status"), _norm("total_price"), _norm("total")},
        "budget": {_norm("planned_spend"), _norm("budget"), _norm("planned budget")},
    }
    out = {"ga4": [], "shopify": [], "budget": [], "unknown": []}
    files = sorted(glob.glob(str(Path(data_dir) / "*.csv")))
    for fp in files:
        cells = _signature(Path(fp))
        scores = {role: len(cells & disc) for role, disc in discriminators.items()}
        # budget is narrow; prefer it only if it uniquely matches and ga4/shopify don't dominate
        role = max(scores, key=scores.get)
        if scores[role] == 0:
            out["unknown"].append(fp)
        else:
            out[role].append(fp)
    return out


# ----------------------------- readers ------------------------------------
_NUM_RE = re.compile(r"[^0-9.\-]")
_EU_RE = re.compile(r"^\s*\d{1,3}(\.\d{3})+,\d+\s*$")        # 1.234.567,89
_PAREN_NEG_RE = re.compile(r"^\s*\(.*\)\s*$")                # (500.00) -> negative


def _clean_one(v):
    """Parse one money/number string, handling EU decimals and accounting negatives
    without silently corrupting the value."""
    if v is None:
        return np.nan
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "(not set)", "(none)"):
        return np.nan
    neg = bool(_PAREN_NEG_RE.match(s))
    if _EU_RE.match(s.strip("()")):                          # 1.234,56 -> 1234.56
        s = s.strip("()").replace(".", "").replace(",", ".")
    else:
        s = _NUM_RE.sub("", s.strip("()"))
    if s in ("", ".", "-"):
        return np.nan
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return -x if neg else x


def _to_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.map(_clean_one), errors="coerce")


def _parse_dates(raw: pd.Series, fmt):
    """Format-first (deterministic) then a tolerant fallback for rows still NaT, so a
    YYYY-MM-DD or ISO GA4 export parses even when the configured format is YYYYMMDD."""
    d = pd.to_datetime(raw, format=fmt, errors="coerce") if fmt else \
        pd.to_datetime(raw, errors="coerce")
    if d.isna().any():
        fallback = pd.to_datetime(raw[d.isna()], errors="coerce")
        d = d.fillna(fallback)
    return d


def read_ga4(paths_list: list[str]) -> pd.DataFrame:
    blk = _config.schema()["inputs"]["ga4"]
    frames = []
    expected = {_norm(a) for al in blk["aliases"].values() for a in al}
    for fp in paths_list:
        hdr = _find_header_row(Path(fp), expected)
        df = pd.read_csv(fp, skiprows=hdr, dtype="string")
        df = _rename_to_canonical(df, blk["aliases"])
        for req in blk["required_canonical"]:
            if req not in df.columns:
                raise IngestError(f"GA4 file {Path(fp).name} missing '{req}'. Headers seen: {list(df.columns)}")
        # tolerant date parse (format-first, then fallback); drop unparseable rows
        # (e.g. a stacked second date-range table). Guard against a total parse failure.
        df["date"] = _parse_dates(df["date"], blk["date_format"])
        if df["date"].notna().mean() < 0.5:
            raise IngestError(f"GA4 file {Path(fp).name}: <50% of date rows parsed — "
                              f"check date format. Sample: {df['date'].head(3).tolist()}")
        df = df[df["date"].notna()].copy()
        sm = df["source_medium"].fillna("(other) / (none)")
        df["_source"] = sm.str.split("/").str[0].str.strip().str.lower()
        df["_medium"] = sm.str.split("/").str[1].fillna("").str.strip().str.lower()
        df["sessions"] = _to_num(df.get("sessions", pd.Series(index=df.index)))
        df["conversions"] = _to_num(df.get("conversions", pd.Series(index=df.index, dtype="float")))
        df["revenue"] = _to_num(df.get("revenue", pd.Series(index=df.index, dtype="float")))
        df["campaign"] = df.get("campaign", pd.Series("(not set)", index=df.index)).fillna("(not set)")
        df["ad_cost"] = _to_num(df["ad_cost"]) if "ad_cost" in df.columns else np.nan
        frames.append(df[["date", "_source", "_medium", "campaign",
                           "sessions", "conversions", "revenue", "ad_cost"]])
    return pd.concat(frames, ignore_index=True)


def read_shopify(paths_list: list[str], cfg: dict) -> pd.DataFrame:
    blk = _config.schema()["inputs"]["shopify"]
    expected = {_norm(a) for al in blk["aliases"].values() for a in al}
    frames = []
    for fp in paths_list:
        hdr = _find_header_row(Path(fp), expected)
        df = pd.read_csv(fp, skiprows=hdr, dtype="string")
        df = _rename_to_canonical(df, blk["aliases"])
        for req in blk["required_canonical"]:
            if req not in df.columns:
                raise IngestError(f"Shopify file {Path(fp).name} missing '{req}'. Headers seen: {list(df.columns)}")
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
        df = df[df["created_at"].notna()].copy()
        keep = set(cfg["revenue"]["keep_financial_status"])
        if "financial_status" in df.columns:
            df = df[df["financial_status"].str.lower().isin(keep)]
        tp = _to_num(df["total_price"])
        disc = _to_num(df["total_discounts"]) if "total_discounts" in df.columns else 0.0
        refu = _to_num(df["total_refunds"]) if "total_refunds" in df.columns else 0.0
        df["net_revenue"] = (tp.fillna(0) - pd.Series(disc).fillna(0) - pd.Series(refu).fillna(0)).clip(lower=0)
        tz = cfg.get("reporting_timezone", "UTC")
        df["date"] = df["created_at"].dt.tz_convert(tz).dt.normalize().dt.tz_localize(None)
        frames.append(df[["date", "net_revenue"]])
    out = pd.concat(frames, ignore_index=True)
    return out.groupby("date", as_index=False)["net_revenue"].sum()


# ----------------------------- channel map --------------------------------
def map_channels(df: pd.DataFrame) -> pd.DataFrame:
    cm = _config.channel_map()
    paid_re = re.compile(cm["paid_medium_regex"], re.I)
    df = df.copy()
    df["_is_paid"] = df["_medium"].fillna("").str.match(paid_re)

    def to_channel(row):
        for rule in cm["rules"]:
            if not re.search(rule["source_regex"], row["_source"] or "", re.I):
                continue
            if rule.get("require_paid") and not row["_is_paid"]:
                continue
            if rule.get("medium_regex") and not re.search(rule["medium_regex"], row["_medium"] or "", re.I):
                continue
            return rule["channel"]
        return "Other"

    df["channel"] = df.apply(to_channel, axis=1)

    ct_rules = cm["campaign_type_rules"]

    def to_ctype(name):
        n = str(name).lower()
        for rule in ct_rules:
            if re.search(rule["token_regex"], n, re.I):
                return rule["type"]
        return "Unspecified"

    df["campaign_type"] = df["campaign"].map(to_ctype)
    return df


# ----------------------------- reconcile ----------------------------------
def reconcile(ga4: pd.DataFrame, shopify: pd.DataFrame) -> pd.DataFrame:
    """Allocate Shopify daily net revenue across channels by GA4 revenue share.
    Children sum exactly to the Shopify daily total (deterministic largest-remainder)."""
    grp = (ga4.groupby(["date", "channel", "campaign_type", "campaign"], as_index=False)
           .agg(ga4_rev=("revenue", "sum"), sessions=("sessions", "sum"),
                conversions=("conversions", "sum"), ad_cost=("ad_cost", "sum")))
    shop = shopify.set_index("date")["net_revenue"]
    out = []
    for date, day in grp.groupby("date", sort=True):
        day = day.sort_values(["channel", "campaign_type", "campaign"]).copy()
        total = float(shop.get(date, np.nan))
        share_base = day["ga4_rev"].fillna(0)
        if not np.isfinite(total):
            day["revenue"] = share_base                     # no Shopify day -> use GA4 as-is
            day["is_allocated"] = False
        elif share_base.sum() <= 0:
            n = len(day)
            day["revenue"] = total / n
            day["is_allocated"] = True
        else:
            raw = share_base / share_base.sum() * total
            # largest-remainder rounding to 2 decimals, deterministic tie-break
            cents = np.floor(raw * 100).astype("int64")
            remainder = total * 100 - cents.sum()
            frac = (raw * 100 - cents)
            order = day.assign(_f=frac.values).sort_values(
                ["_f", "channel", "campaign_type", "campaign"], ascending=[False, True, True, True]).index
            add = int(round(remainder))
            cents.loc[order[:max(0, add)]] += 1
            day["revenue"] = cents.values / 100.0
            day["is_allocated"] = True
        out.append(day)
    res = pd.concat(out, ignore_index=True)
    return res


# ----------------------------- spend --------------------------------------
def attach_spend(panel: pd.DataFrame, budget_present: bool) -> tuple[pd.DataFrame, str]:
    """3-tier spend. Tier1 explicit cost file (handled by caller as budget=future).
    Tier2 GA4 ad_cost. Tier3 NA (never 0)."""
    panel = panel.copy()
    if panel["ad_cost"].notna().any() and panel["ad_cost"].fillna(0).sum() > 0:
        panel["spend"] = panel["ad_cost"]
        tier = "ga4_ad_cost"
    else:
        panel["spend"] = np.nan
        tier = "none"
    val, status = _roas.roas(panel["revenue"].values, panel["spend"].values)
    panel["roas"] = val
    panel["roas_status"] = status
    panel["spend_tier"] = tier
    return panel, tier


# ----------------------------- report -------------------------------------
@dataclass
class IngestReport:
    n_days: int = 0
    date_min: str = ""
    date_max: str = ""
    channels: list = field(default_factory=list)
    reconciliation_max_abs_residual: float = 0.0
    spend_tier: str = "none"
    unknown_files: list = field(default_factory=list)
    n_segments: int = 0

    def to_dict(self):
        return self.__dict__


# ----------------------------- entry --------------------------------------
def load_panel(data_dir=None, config_dir=None):
    """Return (panel_df, IngestReport). Pure/offline; writes nothing under data/."""
    data_dir = Path(data_dir) if data_dir else paths.data_dir()
    cfg = _config.run_config()
    files = classify_files(data_dir)
    if not files["ga4"]:
        raise IngestError(f"no GA4 file found in {data_dir}")
    if not files["shopify"]:
        raise IngestError(f"no Shopify file found in {data_dir}")

    ga4 = map_channels(read_ga4(files["ga4"]))
    shop = read_shopify(files["shopify"], cfg)
    panel = reconcile(ga4, shop)
    panel, tier = attach_spend(panel, bool(files["budget"]))

    # reconciliation invariant check
    chk = panel.groupby("date")["revenue"].sum()
    shop_idx = shop.set_index("date")["net_revenue"]
    common = chk.index.intersection(shop_idx.index)
    resid = float((chk.loc[common] - shop_idx.loc[common]).abs().max()) if len(common) else 0.0

    panel = panel.sort_values(["date", "channel", "campaign_type", "campaign"]).reset_index(drop=True)
    rep = IngestReport(
        n_days=int(panel["date"].nunique()),
        date_min=str(panel["date"].min().date()),
        date_max=str(panel["date"].max().date()),
        channels=sorted(panel["channel"].unique().tolist()),
        reconciliation_max_abs_residual=resid,
        spend_tier=tier,
        unknown_files=[Path(f).name for f in files["unknown"]],
        n_segments=int(panel.groupby(["channel", "campaign_type", "campaign"]).ngroups),
    )
    return panel, rep
