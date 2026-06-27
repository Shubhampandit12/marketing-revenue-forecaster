"""Shared test fixtures + path bootstrap for the CTF-X scored test suite.

Tests run either under pytest:
    cd <repo> && PYTHONPATH=src .venv-scored/bin/python -m pytest -q tests/
or as standalone scripts (when pytest is not installed in the scored venv):
    cd <repo> && .venv-scored/bin/python tests/test_<x>.py

To support both, every test module imports the helpers from this file and is
also runnable via its own `if __name__ == '__main__'` block. We insert src/ onto
sys.path here so `import ctfx` works without PYTHONPATH being set.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "data"
CONFIG_DIR = REPO_ROOT / "config"
MODEL_PATH = REPO_ROOT / "pickle" / "model.pkl"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# ---------------------------------------------------------------------------
# Plain (pytest-free) loaders, memoized so standalone runs load the heavy
# panel/bundle/predict artifacts only once per process.
# ---------------------------------------------------------------------------
_CACHE: dict = {}


def get_cfg():
    if "cfg" not in _CACHE:
        from ctfx import config as C

        _CACHE["cfg"] = C.run_config()
    return _CACHE["cfg"]


def get_panel():
    if "panel" not in _CACHE:
        from ctfx.ingest.load import load_panel

        panel, report = load_panel(data_dir=str(DATA_DIR), config_dir=str(CONFIG_DIR))
        _CACHE["panel"] = panel
        _CACHE["report"] = report
    return _CACHE["panel"]


def get_bundle():
    if "bundle" not in _CACHE:
        from ctfx.core import bundle as B

        _CACHE["bundle"] = B.load_bundle(str(MODEL_PATH))
    return _CACHE["bundle"]


def get_staging():
    """The canonical staging frame from a single predict() run (memoized)."""
    if "staging" not in _CACHE:
        from ctfx.predict_core import predict

        _CACHE["staging"] = predict(get_panel(), get_bundle(), str(DATA_DIR), get_cfg())
    return _CACHE["staging"]


# ---------------------------------------------------------------------------
# pytest fixtures (only defined when pytest is importable). Session-scoped so the
# panel + bundle + cfg load exactly once across the whole test session.
# ---------------------------------------------------------------------------
try:
    import pytest

    @pytest.fixture(scope="session")
    def cfg():
        return get_cfg()

    @pytest.fixture(scope="session")
    def panel():
        return get_panel()

    @pytest.fixture(scope="session")
    def bundle():
        return get_bundle()

    @pytest.fixture(scope="session")
    def staging():
        return get_staging()

except ImportError:  # pragma: no cover - standalone mode
    pytest = None


# ---------------------------------------------------------------------------
# Standalone-runner helper: discover and run every test_* function in a module's
# globals, injecting fixtures by parameter name. Prints PASS/FAIL, returns an
# exit code (0 all-pass, 1 any-fail) for use in `if __name__ == '__main__'`.
# ---------------------------------------------------------------------------
def run_standalone(module_globals: dict) -> int:
    import inspect
    import traceback

    providers = {
        "cfg": get_cfg,
        "panel": get_panel,
        "bundle": get_bundle,
        "staging": get_staging,
    }
    tests = sorted(
        (name, fn)
        for name, fn in module_globals.items()
        if name.startswith("test_") and callable(fn)
    )
    passed = failed = 0
    for name, fn in tests:
        try:
            sig = inspect.signature(fn)
            kwargs = {p: providers[p]() for p in sig.parameters if p in providers}
            fn(**kwargs)
            print(f"PASS  {name}")
            passed += 1
        except Exception:  # noqa: BLE001 - report any failure
            print(f"FAIL  {name}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0
