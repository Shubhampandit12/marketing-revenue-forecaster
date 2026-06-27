"""Optional future-budget input -> per-channel spend for each horizon.

If a budget*.csv exists in DATA_DIR it is used; otherwise spend is unknown and
ROAS is reported null (carry-forward of historical spend is used only when
historical spend exists, which the GA4-only fixtures do not have).
"""
from __future__ import annotations
import glob
import re
import unicodedata
from pathlib import Path
import pandas as pd
import numpy as np

from . import config as _config


def _norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_budget(data_dir, cfg):
    """Return ({(‘channel’, channel): spend_for_horizon}, source_str) per horizon.

    Result maps horizon -> {(level, name): planned_spend}. source in
    {budget_file, no_spend_basis}.
    """
    g = cfg["budget"]["filename_glob"]
    files = sorted(glob.glob(str(Path(data_dir) / g)))
    if not files:
        return {}, "no_spend_basis"
    blk = _config.schema()["inputs"]["budget"]["aliases"]
    lut = {}
    for canon, al in blk.items():
        lut[_norm(canon)] = canon
        for a in al:
            lut[_norm(a)] = canon
    frames = []
    for fp in files:
        df = pd.read_csv(fp, dtype="string")
        df = df.rename(columns={c: lut.get(_norm(c), c) for c in df.columns})
        frames.append(df)
    bud = pd.concat(frames, ignore_index=True)
    bud["planned_spend"] = pd.to_numeric(bud["planned_spend"], errors="coerce")
    if "horizon_days" in bud.columns:
        bud["horizon_days"] = pd.to_numeric(bud["horizon_days"], errors="coerce")
    by_h = {}
    for _, r in bud.iterrows():
        h = int(r["horizon_days"]) if "horizon_days" in bud.columns and np.isfinite(r["horizon_days"]) else None
        by_h.setdefault(h, {})[("channel", str(r["channel"]))] = float(r["planned_spend"])
    return by_h, "budget_file"
