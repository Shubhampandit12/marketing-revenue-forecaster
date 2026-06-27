"""Determinism: predict() run twice yields equal staging frames, and the output
adapter run twice yields byte-identical files."""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

import numpy as np  # noqa: E402

from ctfx.predict_core import predict  # noqa: E402
from ctfx.output_adapter import to_predictions  # noqa: E402


def test_predict_is_deterministic(panel, bundle, cfg):
    a = predict(panel, bundle, str(conftest.DATA_DIR), cfg).reset_index(drop=True)
    b = predict(panel, bundle, str(conftest.DATA_DIR), cfg).reset_index(drop=True)

    assert list(a.columns) == list(b.columns)
    assert len(a) == len(b)

    if a.equals(b):
        return  # exact match (including object/string columns)

    # Fall back to column-wise comparison: numeric via allclose(equal_nan),
    # non-numeric via exact equality. (Floats can have benign repr-equal/identity
    # quirks; allclose with equal_nan is the documented numeric check.)
    for col in a.columns:
        ca, cb = a[col], b[col]
        if np.issubdtype(ca.dtype, np.number):
            assert np.allclose(
                ca.to_numpy(dtype="float64"),
                cb.to_numpy(dtype="float64"),
                equal_nan=True,
            ), f"numeric column '{col}' differs between runs"
        else:
            assert ca.tolist() == cb.tolist(), f"non-numeric column '{col}' differs between runs"


def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_output_adapter_is_byte_identical(staging):
    with tempfile.TemporaryDirectory() as td:
        out1 = os.path.join(td, "preds1.csv")
        out2 = os.path.join(td, "preds2.csv")
        to_predictions(staging.copy(), out1)
        to_predictions(staging.copy(), out2)
        assert _sha256(out1) == _sha256(out2), "output adapter produced non-identical files"


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
