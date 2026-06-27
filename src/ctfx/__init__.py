"""CTF-X — Calibration-Trust-First probabilistic revenue & ROAS forecaster.

The core library is shared by TWO disjoint entry points:
  * SCORED PATH  (run.sh -> generate_features.py -> predict.py): numpy/pandas/scipy/
    scikit-learn/joblib/holidays/pyyaml only. Zero network, zero LLM, deterministic.
  * DEMO PATH    (app.py + explain.py): adds anthropic/streamlit/plotly/jinja2.

This package (ctfx) and everything reachable from predict.py must NEVER import
anthropic/streamlit/plotly/jinja2. The .ci/offline_guard.py test enforces that.
"""
__version__ = "0.1.0"
