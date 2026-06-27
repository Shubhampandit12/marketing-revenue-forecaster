"""YAML config loaders (pyyaml only)."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import yaml

from . import paths


def _load(name: str) -> dict:
    p = Path(paths.config_dir()) / name
    with open(p, "r") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def schema() -> dict:
    return _load("schema.yaml")


@lru_cache(maxsize=None)
def channel_map() -> dict:
    return _load("channel_map.yaml")


@lru_cache(maxsize=None)
def run_config() -> dict:
    return _load("run_config.yaml")
