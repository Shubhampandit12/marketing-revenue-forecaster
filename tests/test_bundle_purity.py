"""Bundle purity: validate_bundle rejects unpicklable/code-bearing objects (lambdas,
closures, pandas objects) and accepts the real committed bundle."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import conftest  # noqa: E402

from ctfx.core.bundle import validate_bundle, BundleError  # noqa: E402


def test_lambda_in_bundle_raises():
    bad = {"feature_columns": ["a", "b"], "callback": lambda x: x}
    try:
        validate_bundle(bad)
    except BundleError:
        return
    raise AssertionError("validate_bundle accepted a dict containing a lambda")


def test_closure_in_bundle_raises():
    def make_closure():
        captured = [1, 2, 3]

        def inner():
            return captured

        return inner

    try:
        validate_bundle({"fn": make_closure()})
    except BundleError:
        return
    raise AssertionError("validate_bundle accepted a closure")


def test_pandas_object_in_bundle_raises():
    import pandas as pd

    try:
        validate_bundle({"frame": pd.DataFrame({"x": [1, 2, 3]})})
    except BundleError:
        return
    raise AssertionError("validate_bundle accepted a pandas object")


def test_real_bundle_passes(bundle):
    # Must not raise: the committed bundle is pure-data + opaque HGBR leaves.
    validate_bundle(bundle)


if __name__ == "__main__":
    sys.exit(conftest.run_standalone(dict(globals())))
