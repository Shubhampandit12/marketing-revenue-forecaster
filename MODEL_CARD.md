# Model Card — CTF-X Probabilistic Revenue & ROAS Forecaster

CTF-X forecasts ecommerce **revenue** and **blended ROAS** for digital-marketing
agency clients as calibrated **P10/P50/P90** ranges over **30/60/90-day** aggregate
horizons, broken down by channel, campaign type, and campaign. It pairs a global
pooled quantile model with a per-client damped-drift baseline and a
simulate-then-aggregate uncertainty engine. See `ARCHITECTURE.md` for the system
design.

---

## Intended use

- **Who:** digital-marketing agencies managing GA4 + Shopify ecommerce clients.
- **What:** forward-looking revenue/ROAS *ranges* (not point promises) for planning,
  pacing, and budget-allocation conversations, plus an optional reallocation
  recommendation and an associational driver explanation.
- **How:** drop a client's GA4 source/medium export and Shopify order export (and
  optionally a budget file) into `data/`, run one command, and read
  `output/predictions.csv`. The scored path is offline and deterministic.
- **Designed to generalize to an unseen client:** the per-client damped-drift
  baseline (recomputed from that client's own recent history) anchors the level, so
  the model does not require the target client to have been in training.

### Out of scope / not intended for

- Causal incrementality or media-mix decisions (it uses attribution **as-is**, no MMM
  — see Limitations).
- Per-day point forecasts (the engine is built for **aggregate horizon totals**).
- Channels/clients with no usable spend data when ROAS specifically is required (ROAS
  will be reported null — see Limitations).
- Automated budget execution: the recommendation layer is decision support, not an
  optimizer that should be run unattended.

---

## Inputs and outputs

### Inputs (`data/*.csv`, alias-matched via `config/schema.yaml`)

- **GA4 source/medium export** (required): date, source/medium, sessions; optionally
  conversions, revenue, campaign, ad_cost. Provides per-channel **attribution
  shares** and calendar structure.
- **Shopify order export** (required): order created_at + total_price; optionally
  discounts, refunds, financial_status. Provides the **daily revenue truth**:
  net revenue = `total_price − total_discounts − total_refunds`, order-grain,
  clipped ≥ 0, filtered to `paid / partially_refunded / refunded`.
- **Budget file** (optional): per-channel planned spend, optionally per horizon. When
  absent, ROAS is reported null (`no_spend_basis`).

File roles are detected by header signature, not filename; unknown files are skipped.

### Output (`output/predictions.csv`, long shape)

One row per `segment_level × segment_id × horizon_days`. Columns (declared in
`config/schema.yaml`):

| column | meaning |
|---|---|
| `segment_level` | `campaign`, `channel`, `campaign_type`, `total`, or `blended` |
| `segment_id` | the segment name (`ALL` at total level, `BLENDED` at blended level) |
| `horizon_days` | 30 / 60 / 90 |
| `revenue_p10`, `revenue_p50`, `revenue_p90` | revenue range for the horizon total |
| `roas_p10`, `roas_p50`, `roas_p90` | ROAS range (nullable — `NA` when spend unknown) |
| `roas_status` | `ok` / `spend_unknown` / `zero_spend` / `no_revenue` |
| `calib_method` | `simulate_aggregate` |
| `eff_sample_size` | number of Monte Carlo draws (5000) |
| `budget_source` | `budget_file` / `no_spend_basis` |

Format details (column order, dtypes, NA token, float format, long vs wide) are fully
driven by `config/schema.yaml`'s `output` block; nulls are an explicit `NA` token and
`±inf` is scrubbed to `NA` before formatting.

---

## Model

- **Quantile model:** a global pooled scikit-learn `HistGradientBoostingRegressor`
  **quantile triplet** — three estimators with `loss='quantile'`, `quantile` =
  0.1 / 0.5 / 0.9 — trained on log-space daily revenue across all training segments.
  Features: lags `[1,7,14,28]`, EWMA half-lives `[7,28]`, `roll_std_28`, calendar /
  holiday features (`is_holiday`, `is_bfcm`, `is_dec`, day-of-week & month sin/cos,
  `is_weekend`), and an integer segment id. All lag/EWMA features are leakage-safe
  (strictly pre-`t`).
- **Damped-drift baseline:** computed **in revenue space** from each client's own
  recent tail (default 56 days) as a recency-weighted mean daily revenue projected by
  a bounded multiplicative drift (±1%/day) damped by `phi = 0.92`. It is stateless and
  recomputed at predict time.
- **Re-anchoring:** the baseline anchors P50; the model contributes only its
  **relative quantile spread** (per-day log-distances P50−P10 and P90−P50), clamped to
  `≤ 1.5` log units. This is what lets CTF-X extrapolate to an unseen client's revenue
  level while still learning calendar/seasonal width from the pooled data.
- **Packaging:** the model ships as a pure-data joblib bundle; `predict()` refuses to
  run on a sklearn **major-version mismatch** (cross-major HGBR unpickling can silently
  corrupt). Trained with `seed = 1729`; committed card records `sklearn 1.9.0`,
  `numpy 2.5.0`, 16 features, 8 segments on a 300-day synthetic training panel.

---

## Uncertainty (three-stage, simulate-then-aggregate)

1. **Per-segment horizon log-sigma** combines a **systematic** component
   (`0.12 · sqrt(H/30)`, grows mildly with horizon, does not wash out under
   aggregation) and an **idiosyncratic** component (`sigma_day / sqrt(H_eff)`, where
   the daily log-sigma derives from the model's P10–P90 spread, capped at 0.8, and
   `H_eff` discounts for AR(1) autocorrelation).
2. **Correlated draws:** 5000 mean-preserving lognormal segment totals per horizon,
   with cross-segment correlation from a shrunk one-factor model (repaired to PD,
   Cholesky-factored).
3. **Draw-level bottom-up aggregation:** child draws are summed within each parent
   **before** quantiling (campaign → channel / campaign_type → total → blended), so the
   hierarchy is coherent and P10/P50/P90 are read off the **sum distribution** — never
   by summing per-day quantiles. ROAS is computed per draw via a spend-safe primitive
   that never returns `±inf`/`NaN`; blended ROAS aggregates only channels with known
   positive spend.

---

## Evaluation

Evaluated by **rolling-origin backtest** (`scripts/backtest.py`) on the project
fixtures, framed with calibration (interval coverage) and accuracy:

- **Calibration (coverage):** the P10–P90 interval achieved **100% coverage across 9
  rolling-origin windows** — i.e., realized totals fell inside the stated band in
  every window. (100% over 9 windows is consistent with well-calibrated-to-slightly-
  conservative intervals; the sample is small, so read this as "not under-covering"
  rather than precisely 80%.)
- **Accuracy vs naive at long horizon:** at the **90-day** horizon the model's median
  absolute percentage error was **~13%**, versus **~24%** for a naive
  carry-forward baseline — a clear skill gain where it matters most.
- **Honest short-horizon caveat:** at the **30-day** horizon the naive carry-forward is
  **competitive (~7%)**; the model's advantage grows with horizon and is modest-to-none
  at 30 days. The committed `model.card.json` records a 30-day carry-forward MAE
  benchmark alongside the trained model for exactly this comparison.

Quantile models are properly scored with the **pinball (quantile) loss** and
intervals with coverage; the numbers above are the headline coverage/accuracy summary
from the backtest, not a full pinball table.

---

## Limitations

- **Attributed, not incremental (no MMM).** CTF-X consumes GA4 attribution **as-is**.
  It does **not** estimate incrementality or run media-mix modeling. Channel-level
  revenue and ROAS reflect the attribution in the data, including last-click /
  platform-reported biases. Treat per-channel ROAS as attributed, not causal.
- **ROAS may be null.** Spend is 3-tier (explicit budget file → GA4 `ad_cost` →
  none). With no spend basis, ROAS columns are `NA` with `roas_status = spend_unknown`
  / `no_spend_basis` by design — the system never fabricates a denominator. Blended
  ROAS covers only channels with known positive spend, so it is a partial-coverage
  blend, not whole-account ROAS.
- **Small-data caveats.** Intervals come from a Monte Carlo engine, not a large-sample
  conformal calibration; config carries a `min_conformal_windows = 9` threshold below
  which a block-bootstrap downgrade is intended. Budget/saturation curves require
  enough distinct spend levels (`min_spend_levels = 6`) and spend variation
  (`CV ≥ 0.15`) to identify curvature; otherwise they fall back to log-linear or flat
  (no response) with an explicit status. The 100%-over-9-windows coverage result is
  from a small backtest and should not be over-interpreted as an exact 80% interval.
- **GA4 ↔ Shopify reconciliation assumptions.** Shopify net revenue is the daily total
  truth and is **allocated across channels by GA4 revenue share** (deterministic
  largest-remainder). This assumes GA4's per-channel revenue *shares* are a reasonable
  proxy for how Shopify revenue splits by channel; if GA4 tagging is incomplete or
  miscategorized, the channel-level split inherits that error (totals still reconcile
  exactly). Days with no Shopify total fall back to GA4 revenue as-is; all-zero GA4
  share splits evenly.
- **Extrapolation is refused, not guessed.** Budget what-ifs beyond `1.75×` a
  channel's historical max spend are explicitly **refused** (`extrapolation_refused`)
  rather than extrapolated, and reallocation recommendations only fire when they beat
  do-nothing within a `0.30` decision-risk threshold. This is conservative by design:
  CTF-X will decline to recommend rather than overreach.
- **Synthetic fixture caveat.** The committed model and the backtest numbers above are
  trained/evaluated on **synthetic fixtures** (`scripts/make_fixtures.py`; 300-day
  panel, 8 segments, `spend_tier = none`). They demonstrate the pipeline and its
  calibration behavior, but are **not** a benchmark on real agency data. Expect
  different (and likely wider, noisier) error and coverage on production data, and
  retrain on real history before relying on the figures.
- **Demo LLM explanation is associational.** The "Driver Analysis & Forecast
  Explanation" never computes numbers (figures are code-substituted tokens), uses a
  closed driver enum, and a causal-verb linter — it is explicitly framed as
  association/hypothesis, **not** proven causation, and is part of the demo path only
  (it never affects the scored output).
