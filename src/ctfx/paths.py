"""Repo-root-relative path resolution. Never depends on cwd (uses __file__).

Env overrides allow run.sh / tests to point elsewhere, but defaults resolve to
the repo root so a clean clone works from any directory.
"""
from __future__ import annotations
import os
from pathlib import Path

# src/ctfx/paths.py -> repo root is three parents up.
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve(env: str, default_rel: str) -> Path:
    val = os.environ.get(env)
    return Path(val).expanduser().resolve() if val else (REPO_ROOT / default_rel)


def data_dir() -> Path:
    return _resolve("CTFX_DATA_DIR", "data")


def pickle_path() -> Path:
    return _resolve("CTFX_MODEL_PATH", "pickle/model.pkl")


def output_path() -> Path:
    return _resolve("CTFX_OUTPUT_PATH", "output/predictions.csv")


def config_dir() -> Path:
    return _resolve("CTFX_CONFIG_DIR", "config")


def work_dir() -> Path:
    """Scratch/working dir — features artifact + reports. Never written into data/."""
    return _resolve("CTFX_WORK_DIR", "build")
