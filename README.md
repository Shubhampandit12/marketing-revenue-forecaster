# CTF-X — Probabilistic Revenue & ROAS Forecaster

An AI-assisted forecasting utility for digital-marketing agencies. Drop GA4
source/medium exports + Shopify order exports (and optionally a budget file) into
`data/`, run one command, and get **calibrated P10/P50/P90 ranges** for ecommerce
revenue and blended ROAS over **30/60/90-day** aggregate horizons — broken down by
channel / campaign-type / campaign — plus a grounded plain-English explanation and a
budget-reallocation recommendation.

Built for the NetElixir *AIgnition 2026* problem statement. Attribution is used
as-is (no MMM, no attribution rebuild).

**ROAS works out-of-the-box:** the committed GA4 fixture carries a `Cost` column, so
blended ROAS computes from real historical spend for the paid channels (Google /
Microsoft / Meta Ads) — about **3.0x at 30/60/90d** — while organic/direct stay null.
The P10/P90 bands are **backtest-calibrated** (a frozen, per-horizon conformal-style
multiplier, floored to stay conservative on thin data).

## Quick start (scored path)

```bash
python3 -m venv .venv-scored && source .venv-scored/bin/activate
pip install -r requirements.txt
python scripts/make_fixtures.py        # writes sample CSVs into data/ (already committed)
python train.py                        # writes pickle/model.pkl  (already committed)
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

`run.sh DATA_DIR MODEL_PATH OUTPUT_PATH` (all optional; defaults shown). It (1)
generates features from whatever CSVs are in `DATA_DIR`, then (2) loads the pickled
model and writes `predictions.csv`. **No network, no LLM, deterministic.**

## Interactive demo (optional, separate env)

```bash
python3 -m venv .venv-dev && source .venv-dev/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
# set ANTHROPIC_API_KEY for a live Claude narrative; otherwise a deterministic
# template narrative is shown. The demo NEVER affects the scored output.
```

## Validate it yourself

```bash
.venv-scored/bin/python .ci/offline_guard.py        # proves scored path imports no LLM/network libs
PYTHONPATH=src .venv-scored/bin/python -m pytest -q  # 26 tests (or run tests/*.py standalone)
python scripts/backtest.py                            # rolling-origin coverage + skill vs naive
```

## Python / environment

- **Python 3.12.** Scored deps pinned in `requirements.txt` (numpy/pandas/scipy/
  scikit-learn/joblib/holidays/pyyaml). Demo deps in `requirements-dev.txt`.
- Pins are the verbatim `pip freeze` of the training venv — unpickling the committed
  model requires the exact `scikit-learn` version (asserted at load time).

## Launch-day output format

`config/schema.yaml`'s `output` block defines the predictions.csv columns/order/
shape. A pure rename/reorder/reshape to match an announced spec is a **one-file edit
with no retraining**.

See `ARCHITECTURE.md` and `MODEL_CARD.md` for the methodology and limitations.
