# CTF-X — Marketing Revenue & ROAS Forecaster

A tool that takes a GA4 export and a Shopify order export for an ecommerce
client and produces a 30/60/90-day revenue and ROAS forecast, broken down by
channel and campaign, as ranges rather than single numbers. Built for the
NetElixir *AIgnition 2026* case-competition problem statement, which asked for
a forecasting tool an agency could hand to a client without an ML background.

## 1. The problem it's solving

Agencies pitching budget decisions to clients usually have a point forecast
("we expect $65K next month") with no sense of how wrong that number might
be. CTF-X instead outputs a P10/P50/P90 range — "probably between $56K and
$76K, most likely around $65K" — because a single number invites false
confidence and a range is what you'd actually want before moving spend
around. It also computes blended ROAS the same way, and (if you supply a
planned-budget file) suggests whether shifting spend between channels is
worth the risk.

It does not do attribution modeling. It takes GA4's channel attribution as
given and forecasts on top of it — see the limitations section below for why
that matters.

## 2. What it does, concretely

Drop a GA4 source/medium export and a Shopify order export (both CSV, in
whatever raw format they come out of the platform — the ingest layer scans
for the header row rather than assuming a fixed skip count) into `data/`,
run one command, and get `output/predictions.csv`: one row per
(segment, horizon), where segment is a campaign, a channel, a campaign type,
the account total, or the spend-weighted blend, and horizon is 30, 60, or 90
days. Each row has `revenue_p10/p50/p90` and, where spend is known,
`roas_p10/p50/p90`.

I ran it end to end against the committed sample fixtures:

```
$ bash run.sh ./data ./pickle/model.pkl ./output/predictions.csv
[generate_features] panel=(1500, 14) segments=8 -> build/features.joblib
[predict] 63 rows -> output/predictions.csv
Done. Predictions written to ./output/predictions.csv
```

The blended 30-day row came out as revenue P50 $65,439 (P10 $55,917 – P90
$76,393) at ROAS 3.03x — and 3.03x / 3.02x at 60 and 90 days too, which makes
sense given ROAS here is closer to a stable ratio of the same channel mix
than something that should swing much with horizon length.

## 3. How the P50 and the P10/P90 band are actually computed

This is the part that's easy to hand-wave, so here's what's really
happening, not just the vocabulary.

**The median forecast isn't the model's output — it's a per-client trend
line.** For each segment, `compute_damped_drift_baseline()` takes that
segment's own recent revenue (the last 56 days, in dollars, not
log-transformed at this stage) and computes a recency-weighted mean, blended
with a shorter recent-window mean so short horizons track the last couple of
weeks more than long ones do. It fits a robust Theil-Sen slope to the log of
that tail for the trend direction, clamps the daily growth rate to ±2%, and
projects forward with the growth damped by `phi = 0.92` per day so a hot
streak doesn't get extrapolated in a straight line for 90 days. This runs
per-segment, at predict time, from that segment's own history — which is
what lets the model produce a forecast for a client it never trained on: the
level comes from their data, not from memorized levels of the training
clients.

**The trained model only contributes the width of the spread around that
line**, not the line itself. A pooled `HistGradientBoostingRegressor`
quantile triplet (three separate estimators, `loss='quantile'` at 0.1 / 0.5
/ 0.9) is trained once across all segments on calendar and lag features.
At predict time its own median prediction is discarded; only the *distance*
between its quantiles (`P50-P10` and `P90-P50`, in log space, clamped to at
most 1.5 log-units) is kept and applied around the damped-drift baseline.
So the model answers "how much does revenue typically vary day to day for a
segment like this, at this time of year," and the per-client trend line
answers "what level is this specific client actually at." That split is the
reason a global model trained on 8 synthetic segments can say anything
useful about a client it's never seen.

**The P10/P90 band for a 30/60/90-day *total* isn't built by adding up daily
bands** (that would be a well-known way to get intervals that are either
absurdly wide or, if you're not careful, wrong in the other direction from
ignoring day-to-day correlation). Instead `uncertainty/montecarlo.py` draws
5,000 correlated log-normal simulations of the whole-horizon total per
segment directly, with the variance built from two pieces — a "systematic"
term that scales with `sqrt(horizon)` and doesn't shrink no matter how many
days you average over, plus an "idiosyncratic" term that does shrink with
horizon length, discounted for AR(1) day-to-day autocorrelation so it
doesn't shrink unrealistically fast. Child segments (campaigns) are summed
into channels and channels into the account total *before* the P10/P50/P90
is read off the draws, not after, so a channel's band is actually the
distribution of its own campaigns' sum rather than three numbers that don't
relate to each other. The whole band is then scaled by a single frozen
multiplier that `train.py` calibrated from a rolling-origin backtest to hit
roughly 80% coverage, floored at 0.75 so a small calibration sample can't
talk itself into overconfident (too-narrow) intervals.

ROAS follows the same per-draw logic — computed per Monte Carlo draw from
revenue divided by spend, never as `revenue/0` or `0/0`, via one shared
`roas()` primitive (`src/ctfx/ingest/roas.py`) that always returns an
explicit status (`ok`, `spend_unknown`, `zero_spend`, `no_revenue`) alongside
the value instead of `inf` or a silent `NaN`.

## 4. Does the calibration actually hold up? (real backtest, not asserted)

I ran the project's own rolling-origin backtest (`scripts/backtest.py`),
which holds out the last H days, forecasts from everything before that, and
checks whether the actual total landed inside the predicted P10-P90 band —
using the exact frozen band multiplier the shipped model uses, not a
separately-tuned number. Three non-overlapping origins per horizon, on the
committed synthetic fixture:

```
H=30d  coverage(P10-P90)=100%  median |%err| model=7.3%  naive1d=11.6%  naive28d=8.9%
H=60d  coverage(P10-P90)=67%   median |%err| model=9.8%  naive1d=20.1%  naive28d=13.2%
H=90d  coverage(P10-P90)=100%  median |%err| model=10.7% naive1d=28.6%  naive28d=12.7%
```

Point-accuracy-wise this is a clean result: the model beats both a
1-day-carry-forward naive and a trailing-28-day-mean naive at every horizon,
and the margin gets bigger as the horizon gets longer (naive forecasting
degrades faster than the model does).

The coverage number is honestly mixed, though, and I want to call that out
rather than bury it: 60-day coverage is 67%, not the ~80% the multiplier is
calibrated toward. With only 3 backtest windows per horizon, that's one
miss out of three (the 2026-01-27 origin: actual $184,171 landed above the
P90 of $183,491, just barely outside). One miss in three windows isn't
enough evidence to say the calibration is actually broken at 60 days — but
it's also not enough evidence to say it's fine. That's the honest state of
it: the mechanism (frozen conformal-style multiplier from a rolling-origin
backtest, floored so it can't over-shrink) is sound, but with only 9 backtest
windows total across three horizons, the reported coverage numbers are a
small-sample estimate, not a guarantee, and the model card says as much.

## 5. Why the scored path and the demo/LLM path are kept structurally apart

The forecast itself (`run.sh` → `generate_features.py` → `predict.py`) never
imports an LLM, network, or dashboard library — only numpy / pandas / scipy /
scikit-learn / joblib / holidays / pyyaml. The Streamlit demo and the
"driver analysis" narrative (`app.py`, `explain.py`) live in a separate
`requirements-dev.txt` and are never imported by the scored entry points;
`explain.py` imports the `anthropic` SDK lazily, inside the function call
that needs it, specifically so it can't leak onto the scored import graph
even by accident.

That's an easy claim to make and an easy one to get subtly wrong (one stray
top-level import and the "offline" path silently isn't), so it's checked by
`.ci/offline_guard.py` with two independent proofs rather than one: a static
AST walk that parses `predict.py` and `generate_features.py` and recursively
follows every first-party `ctfx.*` import to make sure a forbidden module
name never appears anywhere reachable, and a dynamic check that imports
`predict` in a clean subprocess and asserts none of `anthropic / streamlit /
plotly / jinja2 / requests / urllib3 / httpx / openai / boto3` ended up in
`sys.modules`. I ran it against the committed code:

```
$ python .ci/offline_guard.py
OFFLINE GUARD: static scan clean (17 scored modules, no forbidden imports).
OFFLINE GUARD: dynamic import clean (predict imported, no forbidden modules in sys.modules).
OFFLINE GUARD: PASS
```

The LLM narrative itself is worth a note too: it never generates a number.
`explain.py` pre-computes every figure as a token like `{{REV_P50_30}}` and
substitutes the real value in *after* the model responds, so the model
literally cannot fabricate a figure — an emitted token that isn't in the
known set is left untouched rather than trusted. It also runs a regex pass
that rewrites causal phrasing ("caused", "because of", "led to") to
"associated with", because the forecast is correlational and shouldn't be
described as if the model knows what drove a number. Without an API key set
it falls back to a deterministic f-string template with the same guarantees,
so the demo always produces a complete narrative offline.

## 6. A gotcha I hit running this

`run.sh` exports `PYTHONHASHSEED=0` and pins `OMP_NUM_THREADS` /
`OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` to 1 before invoking Python, for
determinism and to avoid BLAS thread contention. `scripts/backtest.py`
doesn't go through `run.sh` — it's invoked directly — so those threading
env vars are never set. Running it, I watched it burn several minutes of
wall clock and 300-500%+ CPU fitting nine HistGradientBoostingRegressor
triplets that should each take a couple of seconds on ~1,500 rows: eight
cores fighting each other across nine sequential model fits with an
unpinned thread pool each, instead of finishing quickly one at a time. It
still produces correct output — this is a performance footgun, not a
correctness one — but if I were adding to this project, `scripts/backtest.py`
setting the same thread-count env vars `run.sh` does would be the first
easy fix I'd make.

## 7. Tests

The suite (`tests/`, 32 cases) is oriented around a few specific correctness
properties rather than incidental coverage: leakage safety (a lag feature
computed on the full panel and on a panel truncated 100 days later must be
byte-identical on every overlapping row, or a feature is peeking into the
future), determinism (`predict()` run twice yields the same output, and the
CSV writer produces byte-identical files across runs), bundle purity (the
pickled model bundle rejects lambdas, closures, and pandas objects — it has
to unpickle on a clean machine with zero project code on the path), the ROAS
edge cases (never `inf`, never a silent `NaN` from `0/0`), monotonicity of
every P10/P50/P90 triplet, and an actual end-to-end invocation of `run.sh`
that checks the real output CSV's column order and null rendering. I ran it
myself against the committed fixtures and model:

```
$ PYTHONPATH=src python -m pytest -q
................................                                    [100%]
32 passed, 2766 warnings in 19.18s
```

(The warnings are all a NumPy 2.5 deprecation notice from joblib's unpickler
touching `array.shape` directly — harmless, not something this project's
code triggers.)

## 8. Limitations, stated plainly

- **Attribution is taken as given.** CTF-X forecasts on top of whatever
  channel each GA4 session/conversion is already attributed to. It doesn't
  attempt incrementality or media-mix modeling, so if GA4's last-click
  attribution over- or under-credits a channel, that bias flows straight
  into the per-channel forecast.
- **The committed model is trained and backtested on synthetic fixtures**
  (`scripts/make_fixtures.py`, 300 days, 8 segments, seeded), not real
  agency data. The pipeline, the calibration mechanism, and the ROAS logic
  are real and tested; the specific coverage/accuracy numbers above describe
  this fixture, not a production client, and would need to be re-measured
  after retraining on real history.
- **The 60-day coverage backtest above is a 3-window sample.** Treat it as
  "not obviously broken" rather than a validated 80% interval.
- **ROAS is null, not guessed, when spend is unknown.** Spend comes from an
  explicit budget file, then a GA4 cost column if present, and is otherwise
  left unknown rather than assumed to be zero or backfilled — so ROAS is
  `NA` for organic and direct traffic by design, not by omission.
- **Budget reallocation refuses to extrapolate.** The saturation curves
  (Michaelis-Menten fit per channel, falling back to log-linear when spend
  doesn't vary enough to identify curvature) hard-refuse any what-if beyond
  1.75x a channel's historical max spend rather than extrapolating a curve
  fit on a narrow spend range.

## 9. How to run it

```bash
# scored path (offline, deterministic, no LLM)
python3 -m venv .venv-scored && source .venv-scored/bin/activate
pip install -r requirements.txt
python scripts/make_fixtures.py        # writes sample CSVs into data/ (already committed)
python train.py                        # writes pickle/model.pkl (already committed)
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv

# checks
python .ci/offline_guard.py
pip install pytest && PYTHONPATH=src python -m pytest -q
python scripts/backtest.py             # rolling-origin coverage + naive comparison

# interactive demo (separate env, needs an ANTHROPIC_API_KEY for the live
# narrative; falls back to a deterministic template without one)
python3 -m venv .venv-dev && source .venv-dev/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Python 3.12; scored dependencies are a pinned `pip freeze` of the training
venv, because unpickling the committed model requires the exact
scikit-learn version it was trained with (`predict()` checks this and
refuses to run on a major-version mismatch rather than risk silently
corrupted output).

## 10. Layout

```
ctfx/
├─ run.sh                    scored entry point: features -> predict
├─ generate_features.py      data/ -> canonical panel -> features.joblib
├─ predict.py                panel + pickled bundle -> predictions.csv
├─ train.py                  fits the HGBR triplet, writes pickle/model.pkl
├─ app.py                    Streamlit demo (adds streamlit/plotly)
├─ explain.py                LLM narrative layer (demo only, lazy anthropic import)
│
├─ src/ctfx/
│  ├─ ingest/load.py         header-signature file classification, GA4/Shopify
│  │                         readers, channel mapping, revenue reconciliation
│  ├─ ingest/roas.py         the one spend-safe ROAS primitive
│  ├─ features.py            leakage-safe lag/EWM features + damped-drift baseline
│  ├─ predict_core.py        quantile spread re-anchored to the client's own baseline
│  ├─ uncertainty/montecarlo.py   simulate-then-aggregate uncertainty engine
│  ├─ saturation.py          per-channel spend response curves
│  ├─ recommend.py           budget-reallocation ranking vs do-nothing
│  ├─ output_adapter.py      sole writer of predictions.csv (schema-driven)
│  └─ core/bundle.py         pure-data model bundle validate/dump/load
│
├─ config/
│  ├─ schema.yaml            input aliasing + output CSV contract
│  ├─ run_config.yaml        seed, horizons, uncertainty and budget knobs
│  └─ channel_map.yaml       GA4 source/medium -> channel regex rules
│
├─ data/                     sample GA4/Shopify/budget fixtures
├─ pickle/model.pkl          committed trained bundle
├─ scripts/make_fixtures.py  generates the sample data/
├─ scripts/backtest.py       rolling-origin coverage + naive comparison
├─ .ci/offline_guard.py      static + dynamic proof the scored path stays offline
└─ tests/                    pytest suite (leakage, determinism, purity, contract, roas)
```

See `ARCHITECTURE.md` for the full data-flow writeup and `MODEL_CARD.md` for
intended use, evaluation methodology, and the complete limitations list.
