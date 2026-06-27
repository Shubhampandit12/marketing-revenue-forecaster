# CTF-X — Architecture

CTF-X is a probabilistic revenue + ROAS forecaster for digital-marketing agencies.
It ingests GA4 source/medium exports and Shopify order exports (plus an optional
budget file), and produces calibrated **P10/P50/P90** ranges for ecommerce revenue
and blended ROAS over **30/60/90-day** aggregate horizons, broken down by channel,
campaign type, and campaign — plus an optional budget-reallocation recommendation
and a grounded plain-English explanation.

This document describes how the system is put together. For intended use,
inputs/outputs, evaluation, and limitations, see `MODEL_CARD.md`.

---

## 1. Keystone: one core library, two disjoint entry points

There is exactly **one** core library, `src/ctfx`, and **two** entry paths into it
that never overlap:

### Scored path (deterministic, offline, no LLM)

```
run.sh DATA_DIR MODEL_PATH OUTPUT_PATH
  └─ generate_features.py   (ingest data/ -> canonical panel -> features.joblib)
  └─ predict.py             (load panel + pickled bundle -> predictions.csv)
```

The scored path imports **only** `numpy / pandas / scipy / scikit-learn / joblib /
holidays / pyyaml`. It performs no network I/O, runs no LLM, and is deterministic
(seeds + pinned BLAS threads, see §8). `run.sh` sets `PYTHONHASHSEED=0` and
`OMP/OPENBLAS/MKL_NUM_THREADS=1`, then runs the two steps with no `pip install` and
no network.

### Demo path (interactive, adds LLM + dashboard libs)

```
app.py            (Streamlit dashboard; adds streamlit / plotly)
explain.py        ("Driver Analysis & Forecast Explanation"; lazy-imports anthropic)
```

The demo path is where Claude runs. It adds `anthropic / streamlit / plotly` and is
strictly additive: **it never affects the scored `predictions.csv`.** `explain.py`
is never imported by the scored entry points, and it lazy-imports `anthropic`
*inside* the call (never at module top), so the SDK can never leak onto the scored
path.

### The offline guard proves the boundary holds

`.ci/offline_guard.py` enforces the separation with two independent proofs:

- **Static (AST):** parses `predict.py` and `generate_features.py`, then walks every
  first-party `ctfx.*` module they transitively import (following both package and
  submodule imports, including relative imports), collecting every top-level imported
  name. It fails if any forbidden name appears anywhere reachable.
- **Dynamic (subprocess):** imports `predict` in a clean subprocess and asserts the
  forbidden modules are absent from `sys.modules` afterward.

Forbidden set: `anthropic, streamlit, plotly, jinja2, requests, urllib3, httpx,
openai, boto3`. Exit 0 + `OFFLINE GUARD: PASS` on success.

---

## 2. Data flow

```
data/*.csv  (GA4 source/medium export, Shopify order export, optional budget file)
   │
   ▼
[W1 ingest]  ctfx/ingest/load.py
   • classify_files()      role detection by header signature (ga4 / shopify / budget / unknown)
   • read_ga4()            robust header scan, alias->canonical, split source/medium
   • read_shopify()        net_revenue = total_price - discounts - refunds (order grain, clipped >=0)
   • map_channels()        ordered regex (config/channel_map.yaml) -> channel + campaign_type
   • reconcile()           allocate Shopify daily total across channels by GA4 revenue share
   • attach_spend()        3-tier spend; ROAS via the spend-safe primitive (ingest/roas.py)
   │
   ▼
canonical daily panel  (date, channel, campaign_type, campaign, revenue, sessions,
                        conversions, spend, roas, roas_status, is_allocated, spend_tier)
   │  serialized to build/features.joblib  + build/_reports/ingest_report.json
   ▼
[W2 features]  ctfx/features.py
   • _segment_daily()                densify per-segment daily revenue (missing days -> 0)
   • build_inference_frame()         one row per (segment, future-day)
   • compute_damped_drift_baseline() per-segment level path from its own recent tail
   │
   ▼
[W3 model]  ctfx/predict_core.py
   • HGBR quantile triplet (loss='quantile', alpha 0.1/0.5/0.9) -> relative spread
   • damped-drift baseline anchors P50; spread clamped to <=1.5 log units
   │  per-segment per-future-day (p10, p50, p90) in REVENUE space
   ▼
[W4 uncertainty]  ctfx/uncertainty/montecarlo.py
   • simulate-then-aggregate: 5000 correlated mean-preserving lognormal segment totals
   • sum draws within parents BEFORE quantiling (campaign->channel/type->total->blended)
   • ROAS per-draw via the spend-safe primitive
   │  canonical staging frame (long; one row per segment_level × segment_id × horizon)
   ▼
[output adapter]  ctfx/output_adapter.py  (sole writer)
   • rename -> reshape -> reorder -> dtype-cast -> scrub inf -> NA token -> float_format
   │  per config/schema.yaml `output` block
   ▼
output/predictions.csv
```

The budget what-if / decision layer (`saturation.py`, `recommend.py`) and the LLM
explanation (`explain.py`) hang off the staging frame on the **demo/analysis** side;
they do not feed `predictions.csv`.

---

## 3. Forecasting pipeline, stage by stage

### W1 — Ingest, reconcile (`ctfx/ingest/load.py`)

- **File classification** is by header *signature*, not filename: each CSV's header
  row is found by scanning up to 50 lines for the row whose normalized cells best
  match the expected aliases (robust to GA4 metadata preambles of arbitrary length),
  then scored against per-role discriminator tokens. Unmatched files are skipped.
- **GA4 read:** alias-driven rename to canonical columns; `source / medium` is split
  into lowercased `_source` / `_medium`; numerics are coerced with a strip-non-numeric
  pass; rows whose date fails to parse are dropped (handles a stacked second
  date-range table).
- **Shopify read:** net revenue is defined as `total_price - total_discounts -
  total_refunds`, computed at **order grain** and clipped at 0, filtered to the
  `keep_financial_status` set (`paid, partially_refunded, refunded`), then summed to a
  daily total in the reporting timezone. This is the **daily revenue truth.**
- **Channel mapping** (`config/channel_map.yaml`): ordered, first-match-wins regex on
  source/medium (paid rules gated by a `paid_medium_regex`), with campaign-type
  inferred from campaign-name tokens; unmatched -> `Other` / `Unspecified`.
- **Reconciliation:** Shopify's daily net-revenue total is **allocated across
  channels by GA4 revenue share**, using deterministic largest-remainder rounding to
  cents so children sum *exactly* to the Shopify daily total. If a day has no Shopify
  total, GA4 revenue is used as-is; if GA4 share is all-zero, the total is split
  evenly. A reconciliation invariant (max abs residual vs Shopify) is recorded in the
  ingest report.
- **Spend is 3-tier:** (1) an explicit cost/budget file (handled as future spend by
  `budget.py`), (2) GA4 `ad_cost` when present and positive, (3) otherwise `NA` —
  **never 0**. ROAS follows from the spend-safe primitive, so ROAS is null when spend
  is unknown rather than fabricated.

### W2 — Features, damped-drift baseline (`ctfx/features.py`)

- Target is **log-space daily revenue** (`to_log`/`from_log` are the single canonical
  transform pair, shared by predict and the uncertainty engine).
- **Leakage discipline:** every lag/EWMA feature for row *t* uses only data strictly
  before *t* (`groupby` + `shift(1)` then roll). Calendar/holiday features are
  date-only (safe).
- Feature columns: lags `[1,7,14,28]`, EWMA half-lives `[7,28]`, `roll_std_28`, and
  calendar/holiday features (`is_holiday`, `is_bfcm`, `is_dec`, day-of-week and month
  sin/cos, `is_weekend`) plus an integer `seg_code` segment id (0 reserved for
  unknown segments).
- **Damped-drift baseline** (`compute_damped_drift_baseline`): computed **in revenue
  space** from each client's own recent tail (default `tail_window=56` days). It is a
  recency-weighted mean daily revenue (the right per-day expectation for a *sum* of a
  zero-inflated series) projected forward by a **bounded multiplicative drift** (from
  first-half vs second-half tail means, clamped to ±1%/day) that is **damped by `phi`
  = 0.92**. It is stateless and recomputed at predict time — this is the mechanism
  that lets the model extrapolate to an **unseen client's revenue level.**

### W3 — Quantile model + re-anchoring (`ctfx/predict_core.py`)

- A **global pooled `HistGradientBoostingRegressor` quantile triplet**
  (`loss='quantile'`, `quantile` = 0.1 / 0.5 / 0.9) is trained on the
  calendar/holiday/lag/EWMA/segment-id features (`train.py`).
- At predict time the model contributes only its **relative quantile spread**: the
  per-day log-distances `q0.5−q0.1` and `q0.9−q0.5`, each **clamped to `[0, 1.5]` log
  units** so a single noisy segment cannot blow up the interval.
- The **damped-drift baseline anchors P50** (`base_log`), and the clamped spread is
  applied around it: `p10 = from_log(base − spread_lo)`, `p50 = from_log(base)`,
  `p90 = from_log(base + spread_hi)`. The triplet is sorted to stay monotone in
  revenue space.
- **Version-skew guard:** `predict()` raises `VersionSkewError` if the installed
  sklearn major version differs from the bundle's, because cross-major unpickling can
  silently corrupt the HGBR.

---

## 4. Uncertainty engine (`ctfx/uncertainty/montecarlo.py`)

**Simulate-then-aggregate**, formulated on **horizon totals** (never on per-day
quantiles). For each horizon H:

1. **Point total per segment** = sum of the daily P50 over the first H days.
2. **Per-segment horizon log-sigma** combines two components:
   - a **systematic** component `sigma_sys = 0.12 · sqrt(H/30)` — grows mildly with
     horizon and does *not* wash out under aggregation, so bands stay honest and
     widen with horizon; and
   - an **idiosyncratic** component `sigma_day / sqrt(H_eff)`, where the daily
     log-sigma comes from the model's daily P10–P90 spread (capped at 0.8) and
     `H_eff = H · (1−phi)/(1+phi)` discounts for AR(1) autocorrelation
     (`ar1_phi_cap = 0.9`) so it shrinks as the window lengthens.
   This avoids the multiplicative explosion of compounding H independent daily
   lognormals.
3. **Correlated, mean-preserving draws:** draw `n_draws = 5000` lognormal segment
   totals. Cross-segment correlation is a **shrunk one-factor model** (loading 0.5,
   shrinkage λ = 0.2 toward identity), repaired to PD via eigenvalue clipping and
   factored by Cholesky (`build_correlation`). Each draw mixes a common shock and a
   correlated idiosyncratic shock; the lognormal is **mean-preserving**
   (`exp(s·z − 0.5·s²)`).
4. **Draw-level bottom-up coherence:** child (campaign) draws are **summed within
   each parent before quantiling** — channel, campaign_type, total, and blended are
   all built by summing the same underlying draws, so the hierarchy is internally
   consistent. P10/P50/P90 are read off the **sum distribution** at each level (never
   by summing per-day quantiles).
5. **ROAS per draw** via the spend-safe primitive (`ingest/roas.py`): `roas()` and
   `blended_roas()` never return `±inf` or `NaN`-from-`0/0`; they return a value plus
   a frozen status (`ok / spend_unknown / zero_spend / no_revenue`). **Blended ROAS is
   computed only over channels with known positive spend** (identical mask on
   numerator and denominator).

A final pass sorts each P10/P50/P90 triplet for monotonicity and asserts no `inf`
in the revenue output.

---

## 5. Budget what-if + decision layer (`saturation.py`, `recommend.py`)

This layer is on the **demo/analysis** side (pure offline numpy — safe to call
anywhere — but not on the scored `predictions.csv` path).

- **Saturation curves** (`saturation.py`): per-channel concave **Michaelis–Menten**
  `vmax·s/(k+s)` response fit from the channel's own spend/revenue history.
  - **Identifiability gate:** if there are fewer than `min_spend_levels = 6` distinct
    spend levels, the curve is `flat` (no response). If spend coefficient of variation
    `CV < cv_threshold = 0.15`, it falls back to a **log-linear** fit (curvature is
    not identifiable). A failed fit also falls back to log-linear.
  - **Hard extrapolation refusal:** any target spend beyond `max_multiplier = 1.75×`
    the channel's historical max spend is refused (status `extrapolation_refused`);
    the response is clamped at the cap.
  - Stateless: curves are recomputed from the test client's history at call time; no
    curve params are stored in the pickle.
- **Reallocation recommendation** (`recommend.py`): holds total budget fixed and
  proposes shifting a `reallocation_step = 10%` step of spend from low- to
  high-marginal-response channels. Each candidate is scored against do-nothing with
  **common random numbers** (the same revenue draws, scaled by each channel's budget
  multiplier), reporting `decision_risk` = the probability the move underperforms
  do-nothing. A move is `recommended` only if `decision_risk <= max_acceptable_risk =
  0.30` and the P50 uplift is positive; otherwise the layer returns `do_nothing`.
  Candidates that hit extrapolation refusal are labeled `refused_extrapolation`.

---

## 6. LLM workflow (`explain.py`, demo path only)

Framed as **"Driver Analysis & Forecast Explanation"** — associational, not causal.
Guardrails so the output can be trusted:

- **The model never writes a number.** `build_facts()` turns the staging frame into
  pre-computed tokens (e.g. `{{REV_P50_30}}`, `{{ROAS_P50_30}}`) plus a
  token→formatted-value map. The LLM sees only tokens and categorical labels; code
  substitutes the real figures **after** generation. Inventing a number is
  structurally impossible, and an emitted unknown token raises and forces the
  fallback.
- **Closed driver enum:** drivers must be chosen from a fixed list (`seasonality,
  holiday/BFCM, spend-change, baseline-trend, attribution-artifact, promotion,
  out-of-support, unknown`).
- **Causal-verb linter:** `_causal_clean()` rewrites causal phrasing
  (`caused/drove/because/led to/…`) to "associated with".
- **Deterministic template fallback:** when `ANTHROPIC_API_KEY` is unset, the SDK is
  missing, or any error occurs, a pure-f-string template narrative is produced (no
  `jinja2`). `generate_explanation()` **never raises**.
- The Claude call (model id `claude-opus-4-8`) is gated on the API key and uses a
  system prompt restating these constraints; `anthropic` is imported lazily inside the
  `try` block.

---

## 7. Output contract (`config/schema.yaml`, `ctfx/output_adapter.py`)

`config/schema.yaml` is the single source of truth for both **input aliasing** and
the **output `predictions.csv` format**. The `output` block declares `shape`
(`long` | `wide`), `column_order`, per-column `dtype` / `nullable` /
`source_field`, an explicit `na_representation` token (`NA`), and `float_format`.

`output_adapter.py` is the **sole writer** of `predictions.csv`. It renames internal
source fields to announced names, optionally pivots to wide, reorders, dtype-casts,
**scrubs `±inf` to the NA token before float-formatting**, and serializes nulls as
the explicit token. Because the format is fully data-driven by `schema.yaml`, a
launch-day rename/reorder/reshape/reformat to match an announced spec is a
**one-file edit with no retraining and no re-pickle**.

Current declared columns (long shape): `segment_level, segment_id, horizon_days,
revenue_p10, revenue_p50, revenue_p90, roas_p10, roas_p50, roas_p90, roas_status,
calib_method, eff_sample_size, budget_source`.

---

## 8. Reproducibility & packaging contract

- **Pure-data pickle** (`ctfx/core/bundle.py`): the model bundle is a plain dict of
  `{int, float, str, bool, None, list, tuple, dict, ndarray, np.generic}` plus the
  fitted HGBR estimators as whitelisted opaque leaves. No lambdas/closures/partials
  or pandas objects are allowed (`validate_bundle` rejects them), so the pickle
  unpickles on a clean clone with **zero project code on the path**. Dumped with
  joblib protocol 5, compress 3.
- **Pinned freeze:** scored dependencies in `requirements.txt` are the verbatim
  `pip freeze` of the training venv (Python 3.12). Demo deps live in
  `requirements-dev.txt`.
- **sklearn version assert:** the bundle records `sklearn_version`; `predict()`
  refuses to run on a major-version mismatch (cross-major HGBR unpickling can silently
  corrupt). The committed `model.card.json` records `sklearn 1.9.0`, `numpy 2.5.0`.
- **Seeds & determinism:** `seed = 1729` (config) is set via `seeds.set_all_seeds`;
  the uncertainty engine derives per-horizon RNGs from a `SeedSequence`. `run.sh`
  exports `PYTHONHASHSEED=0` and pins BLAS threads to 1
  (`OMP/OPENBLAS/MKL_NUM_THREADS=1`) for bit-stable output.
- **schema.yaml output adapter** decouples the launch-day CSV format from the model
  (see §7).

---

## 9. Repo file map

```
ctfx/
├─ run.sh                         scored entry: features -> predict (offline, deterministic)
├─ generate_features.py           scored step 1: data/ -> canonical panel -> features.joblib
├─ predict.py                     scored step 2: panel + bundle -> predictions.csv
├─ train.py                       offline trainer: fits HGBR triplet -> pickle/model.pkl (+ .card.json)
├─ app.py                         DEMO: Streamlit dashboard (adds streamlit/plotly)
├─ explain.py                     DEMO: "Driver Analysis & Forecast Explanation" (lazy anthropic)
│
├─ src/ctfx/
│  ├─ config.py, paths.py, seeds.py     config loaders, path resolution, seeding
│  ├─ ingest/
│  │  ├─ load.py                  W1: classify/read/map/reconcile -> canonical panel; 3-tier spend
│  │  └─ roas.py                  the single spend-safe ROAS primitive (frozen status enum)
│  ├─ features.py                 W2: leakage-safe features + damped-drift baseline
│  ├─ predict_core.py             W3: quantile re-anchoring + version-skew guard; calls W4
│  ├─ uncertainty/montecarlo.py   W4: simulate-then-aggregate uncertainty engine
│  ├─ budget.py                   optional future-budget file -> per-channel/-horizon spend
│  ├─ saturation.py               W5: Michaelis-Menten curves + extrapolation refusal
│  ├─ recommend.py                W5: ranked reallocation vs do-nothing (common random numbers)
│  ├─ output_adapter.py           sole writer of predictions.csv (schema-driven)
│  └─ core/bundle.py              pure-data bundle validate/dump/load
│
├─ config/
│  ├─ schema.yaml                 input aliasing + output CSV contract (single source of truth)
│  ├─ run_config.yaml             runtime knobs (seed, features, horizons, uncertainty, budget, decision)
│  └─ channel_map.yaml            ordered regex source/medium -> channel + campaign_type
│
├─ pickle/
│  ├─ model.pkl                   committed pure-data bundle
│  └─ model.card.json             provenance: versions, seed, features, benchmark, train panel
│
├─ data/                          sample fixtures (ga4_sessions.csv, shopify_orders.csv, budget.csv)
├─ output/predictions.csv         scored output
├─ build/                         work dir (features.joblib, _reports/ingest_report.json)
├─ scripts/
│  ├─ make_fixtures.py            generate sample CSVs into data/
│  └─ backtest.py                 rolling-origin coverage + skill vs naive
├─ .ci/offline_guard.py           AST + subprocess proof: scored path imports no LLM/network libs
├─ tests/                         pytest suite (purity, contract, determinism, leakage, monotonic, roas, …)
├─ requirements.txt               scored deps (pinned freeze)
└─ requirements-dev.txt           demo deps (streamlit/plotly/anthropic)
```
