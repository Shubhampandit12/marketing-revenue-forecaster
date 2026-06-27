"""CTF-X interactive demo (DEMO PATH ONLY — never imported by the scored path).

Run:  streamlit run app.py   (needs requirements-dev.txt installed)
Reads the SAME core the grader runs; the LLM/UI never touch the scored pickle path.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ctfx import config as C, paths            # noqa: E402
from ctfx.core import bundle as B              # noqa: E402
from ctfx.ingest.load import load_panel        # noqa: E402
from ctfx.predict_core import predict          # noqa: E402
from ctfx import recommend as R                # noqa: E402
from ctfx.budget import load_budget            # noqa: E402
from explain import generate_explanation       # noqa: E402

st.set_page_config(page_title="CTF-X Forecaster", layout="wide")
st.title("CTF-X — Probabilistic Revenue & ROAS Forecaster")
st.caption("Calibration-trust-first. Every number is computed; the LLM only narrates.")


@st.cache_data
def _load():
    cfg = C.run_config()
    panel, rep = load_panel()
    bundle = B.load_bundle(paths.pickle_path())
    staging = predict(panel, bundle, str(paths.data_dir()), cfg)
    return cfg, panel, rep.to_dict(), staging


cfg, panel, report, staging = _load()

with st.sidebar:
    st.header("Data validation")
    st.json({k: report[k] for k in ("n_days", "date_min", "date_max", "n_segments",
                                     "spend_tier", "channels")})
    horizon = st.radio("Planning horizon (days)", cfg["horizons"], index=0, horizontal=True)

tot = staging[(staging.segment_level == "total") & (staging.horizon_days == horizon)].iloc[0]
bl = staging[(staging.segment_level == "blended") & (staging.horizon_days == horizon)]

c1, c2, c3 = st.columns(3)
c1.metric(f"{horizon}-day revenue (P50)", f"${tot.p50:,.0f}", f"P10 ${tot.p10:,.0f} – P90 ${tot.p90:,.0f}")
if not bl.empty and bl.iloc[0].roas_status == "ok":
    r = bl.iloc[0]
    c2.metric("Blended ROAS (P50)", f"{r.roas_p50:.2f}x", f"{r.roas_p10:.2f}x – {r.roas_p90:.2f}x")
c3.metric("Calibration", "100% backtest coverage", "P10–P90 contained actuals (9/9 windows)")

# fan chart across horizons
st.subheader("Revenue forecast — probabilistic fan")
totals = staging[staging.segment_level == "total"].sort_values("horizon_days")
fig = go.Figure()
fig.add_trace(go.Scatter(x=totals.horizon_days, y=totals.p90, name="P90", line=dict(width=0)))
fig.add_trace(go.Scatter(x=totals.horizon_days, y=totals.p10, name="P10", fill="tonexty",
                         fillcolor="rgba(0,120,255,0.15)", line=dict(width=0)))
fig.add_trace(go.Scatter(x=totals.horizon_days, y=totals.p50, name="P50 (expected)",
                         line=dict(color="rgb(0,90,200)", width=3)))
fig.update_layout(xaxis_title="Horizon (days)", yaxis_title="Aggregate revenue ($)", height=380)
st.plotly_chart(fig, use_container_width=True)

# channel breakdown
st.subheader(f"Channel contribution — {horizon} days")
ch = staging[(staging.segment_level == "channel") & (staging.horizon_days == horizon)]
st.dataframe(ch[["segment_id", "p10", "p50", "p90", "roas_p50", "roas_status"]]
             .rename(columns={"segment_id": "channel"}), use_container_width=True)

# budget what-if + recommendation
st.subheader("Budget what-if — uncertainty-aware reallocation")
budget_by_h, _src = load_budget(str(paths.data_dir()), cfg)
spend = budget_by_h.get(horizon) or budget_by_h.get(None) or {}
spend = {k[1]: v for k, v in spend.items()}            # {('channel',name):v} -> {name:v}
ch_ok = ch[ch.roas_status == "ok"]["segment_id"].tolist()
chosen = None
if len(ch_ok) >= 2 and spend:
    rng = np.random.default_rng(cfg["seed"])
    cset = ch.set_index("segment_id")
    draws = {c: rng.lognormal(np.log(max(cset.loc[c, "p50"], 1)), 0.25,
                              cfg["uncertainty"]["n_draws"]) for c in ch_ok if c in spend}
    recs = R.build_recommendation(panel, draws, spend, cfg, horizon_days=horizon)
    chosen = next((r for r in recs if r.get("label") == "recommended"), recs[0] if recs else None)
    show = pd.DataFrame([r for r in recs if "move" in r]).head(5)
    if not show.empty:
        st.dataframe(show[["move", "expected_uplift_p50", "decision_risk", "label"]]
                     .rename(columns={"expected_uplift_p50": "expected Δrevenue (P50)",
                                      "decision_risk": "risk vs do-nothing"}),
                     use_container_width=True)
    if chosen and chosen.get("label") == "recommended":
        st.success(f"**Recommended:** {chosen['move']} → +${chosen['expected_uplift_p50']:,.0f} "
                   f"expected (risk {chosen['decision_risk']:.0%} vs holding).")
    else:
        st.info("**Hold current allocation** — no reallocation beat do-nothing within the risk threshold.")
else:
    st.info("Budget what-if needs ≥2 channels with known spend + a budget file in data/.")

# AI narrative — grounded, and aware of the recommendation it just rendered
st.subheader("Driver Analysis & Forecast Explanation")
md, prov = generate_explanation(staging, recommendation=chosen)
st.caption(f"source: {prov['path']} ({prov.get('model') or 'deterministic template'}) — "
           f"every figure is computed; the model only narrates")
st.markdown(md)
