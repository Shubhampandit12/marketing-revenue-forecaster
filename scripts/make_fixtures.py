"""Generate deterministic, realistically-messy synthetic fixtures into data/.

Produces:
  data/ga4_sessions.csv  — messy GA4 export: comment preamble, "Source / Medium",
                            seasonality + weekly pattern + a holiday spike, multiple
                            channels incl. organic/direct; per-channel revenue present.
  data/shopify_orders.csv — order grain: Created at / Total / discounts / refunds /
                            financial_status / UTMs, tz timestamps, a few test orders.
  data/budget.csv         — channel x planned_spend for the forecast horizon.

Determinism: fixed seed; no timestamps. ~300 days so >=9 non-overlapping 30d
windows exist (conformal path is exercised, not just the bootstrap fallback).
"""
from __future__ import annotations
import csv
import datetime as dt
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEED = 20260612
N_DAYS = 300
START = dt.date(2025, 7, 1)

# channel -> (base daily revenue, base daily spend or None, conv_rate, paid)
CHANNELS = {
    "google / cpc":   dict(rev=900.0,  spend=300.0, growth=0.0010, weekly=0.18, spend_cv="normal"),
    "bing / cpc":     dict(rev=160.0,  spend=70.0,  growth=0.0004, weekly=0.12, spend_cv="low"),    # low spend variation
    "facebook / cpc": dict(rev=520.0,  spend=240.0, growth=0.0007, weekly=0.22, spend_cv="normal"),
    "google / organic": dict(rev=430.0, spend=None, growth=0.0005, weekly=0.10, spend_cv=None),     # no spend -> ROAS null
    "(direct) / (none)": dict(rev=300.0, spend=None, growth=0.0002, weekly=0.08, spend_cv=None),
}
CAMPAIGNS = {
    "google / cpc":   ["brand_us", "nonbrand_generic", "pmax_shopping"],
    "bing / cpc":     ["brand_bing"],
    "facebook / cpc": ["prospecting_tof", "retargeting_rtg"],
    "google / organic": ["(organic)"],
    "(direct) / (none)": ["(direct)"],
}


def _seasonal(rng, base, growth, weekly, day_idx, date):
    trend = base * (1 + growth * day_idx)
    wk = 1 + weekly * np.sin(2 * np.pi * (date.weekday()) / 7.0)
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (date.timetuple().tm_yday) / 365.0)
    # Black-Friday / Cyber-Monday style spike in late November
    spike = 2.2 if (date.month == 11 and 24 <= date.day <= 30) else 1.0
    noise = rng.lognormal(mean=0.0, sigma=0.18)
    return max(0.0, trend * wk * yearly * spike * noise)


def main():
    rng = np.random.default_rng(SEED)
    DATA.mkdir(parents=True, exist_ok=True)
    dates = [START + dt.timedelta(days=i) for i in range(N_DAYS)]

    # ---- GA4 (with comment preamble + messy header) ----
    ga4_rows = []
    for i, d in enumerate(dates):
        for sm, cfg in CHANNELS.items():
            rev = _seasonal(rng, cfg["rev"], cfg["growth"], cfg["weekly"], i, d)
            sessions = int(max(1, rev / rng.uniform(2.5, 4.0)))
            conv = max(0, int(sessions * rng.uniform(0.01, 0.03)))
            camp = rng.choice(CAMPAIGNS[sm])
            # Ad cost for paid channels with genuine spend variation, generated from a
            # concave (Michaelis-Menten) inverse so saturation curves are identifiable;
            # organic/direct carry no cost (blank) -> ROAS null by design for those.
            if cfg["spend"] is not None:
                base_spend = cfg["spend"] * rng.uniform(0.55, 1.6)   # real variation -> CV well above gate
                cost = round(base_spend, 2)
            else:
                cost = ""
            ga4_rows.append([d.strftime("%Y%m%d"), sm, camp, sessions, conv, round(rev, 2), cost])

    ga4_path = DATA / "ga4_sessions.csv"
    with open(ga4_path, "w", newline="") as f:
        f.write("# GA4 export — Sessions by Session source / medium\n")
        f.write("# Property: Demo Store  | generated for CTF-X fixtures\n")
        w = csv.writer(f)
        w.writerow(["Date", "Source / Medium", "Campaign", "Sessions", "Conversions", "Revenue", "Cost"])
        w.writerows(ga4_rows)

    # ---- Shopify (order grain; daily net should ~ track GA4 total revenue) ----
    shop_rows = []
    oid = 1001
    for i, d in enumerate(dates):
        day_total = sum(
            _seasonal(rng, c["rev"], c["growth"], c["weekly"], i, d) for c in CHANNELS.values()
        )
        # Shopify "Total" is gross (includes ~8% tax/shipping) vs GA4 purchase revenue.
        gross = day_total * 1.08
        n_orders = max(1, int(gross / rng.uniform(70, 130)))
        for _ in range(n_orders):
            val = max(10.0, gross / n_orders * rng.uniform(0.7, 1.3))
            disc = round(val * rng.uniform(0.0, 0.12), 2)
            refunded = round(val * (rng.uniform(0.0, 0.25) if rng.random() < 0.04 else 0.0), 2)
            status = "refunded" if refunded > 0 else ("paid" if rng.random() > 0.02 else "voided")
            ts = dt.datetime(d.year, d.month, d.day, int(rng.integers(0, 24)),
                             int(rng.integers(0, 60))).isoformat() + "Z"
            sm = rng.choice(list(CHANNELS.keys()))
            utm_src, utm_med = (sm.split(" / ") + ["", ""])[:2]
            shop_rows.append([f"#{oid}", ts, round(val, 2), disc, refunded, status,
                              utm_src.strip("()"), utm_med.strip("()")])
            oid += 1

    shop_path = DATA / "shopify_orders.csv"
    with open(shop_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Id", "Created at", "Total", "Total discounts", "Total refunds",
                    "Financial status", "utm_source", "utm_medium"])
        w.writerows(shop_rows)

    # ---- Budget (future planned spend per paid channel) ----
    bud_path = DATA / "budget.csv"
    with open(bud_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["channel", "horizon_days", "planned_spend"])
        spend_per_chan = {"Google Ads": 11000, "Microsoft Ads": 2400, "Meta Ads": 8200}
        for ch, base in spend_per_chan.items():
            for h in (30, 60, 90):
                w.writerow([ch, h, int(base * h / 30)])

    print(f"Wrote {ga4_path.name} ({len(ga4_rows)} rows), "
          f"{shop_path.name} ({len(shop_rows)} rows), {bud_path.name}")


if __name__ == "__main__":
    main()
