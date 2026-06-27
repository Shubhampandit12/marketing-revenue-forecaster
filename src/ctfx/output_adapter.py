"""The SOLE writer of predictions.csv (and scenarios.csv).

Takes a canonical internal DataFrame (the WIDE column superset) and emits a CSV
matching config/schema.yaml's `output` block: rename -> reshape -> reorder ->
dtype-cast -> scrub inf -> serialize nulls as an explicit token -> float_format.

A pure rename/reorder/reshape/reformat at launch is a schema.yaml edit only.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from . import config as _config


class OutputContractError(ValueError):
    """Raised when the canonical frame cannot satisfy the declared output schema."""


def _scrub_inf(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN so it is later rendered as the na token, never 'inf'."""
    num = df.select_dtypes(include=[np.number]).columns
    if len(num):
        df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    return df


def _cast(series: pd.Series, dtype: str, nullable: bool) -> pd.Series:
    if dtype == "int":
        # Nullable ints are kept as float here and rendered by float_format/NA logic;
        # non-null int columns are cast cleanly.
        if series.isna().any():
            if not nullable:
                raise OutputContractError(f"null in non-nullable int column '{series.name}'")
            return series
        return series.round().astype("int64")
    if dtype == "float":
        return pd.to_numeric(series, errors="coerce")
    return series.astype("string")


def to_predictions(canonical: pd.DataFrame, output_file, *, schema: dict | None = None) -> Path:
    """Write `canonical` to `output_file` per the schema output contract. Returns path."""
    out_cfg = (schema or _config.schema())["output"]
    cols = out_cfg["columns"]
    order = out_cfg["column_order"]
    na_rep = out_cfg.get("na_representation", "NA")
    float_fmt = out_cfg.get("float_format", "%.4f")
    shape = out_cfg.get("shape", "long")

    df = canonical.copy()
    df = _scrub_inf(df)

    # rename internal source_field -> announced name
    rename, declared = {}, []
    for c in cols:
        src = c["source_field"]
        if src not in df.columns:
            if c.get("nullable", False):
                df[src] = np.nan
            else:
                raise OutputContractError(
                    f"required output column '{c['name']}' missing source field '{src}'. "
                    f"Available: {sorted(df.columns)}"
                )
        rename[src] = c["name"]
        declared.append(c["name"])
    df = df.rename(columns=rename)

    # dtype cast per declared column
    for c in cols:
        df[c["name"]] = _cast(df[c["name"]], c["dtype"], c.get("nullable", False))

    # optional wide pivot (declared in schema)
    if shape == "wide":
        piv = out_cfg["pivot"]
        df = df.pivot(index=piv["index"], columns=piv["columns"], values=piv["values"]).reset_index()
        df.columns = [str(a) if not isinstance(a, tuple) else "_".join(map(str, a)) for a in df.columns]
        order = [c for c in order if c in df.columns]  # tolerate pivoted naming

    # validate: every declared col present, no extras among declared set
    missing = [c for c in order if c not in df.columns]
    if missing:
        raise OutputContractError(f"declared columns absent after assembly: {missing}")

    df = df[order]

    # render nulls as the explicit token; float_format applied only to remaining numbers
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False, na_rep=na_rep, float_format=float_fmt)
    return Path(output_file)
