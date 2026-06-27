"""Pure-data model bundle: validate, dump, load.

The bundle is a plain dict of {int,float,str,bool,None,list,tuple,dict,ndarray,
np.generic} PLUS fitted HGBR estimators treated as opaque whitelisted leaves.
No lambdas/closures/partials/pandas objects — so it unpickles on a clean clone
with zero project code on the path.
"""
from __future__ import annotations
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

_ALLOWED_LEAF = (int, float, str, bool, type(None), np.generic, np.ndarray)
_OPAQUE = (HistGradientBoostingRegressor,)


class BundleError(TypeError):
    pass


def validate_bundle(obj, _path="bundle"):
    if isinstance(obj, _OPAQUE):
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise BundleError(f"{_path}: non-str/int key {k!r}")
            validate_bundle(v, f"{_path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            validate_bundle(v, f"{_path}[{i}]")
        return
    if isinstance(obj, _ALLOWED_LEAF):
        return
    raise BundleError(f"{_path}: disallowed type {type(obj).__name__} (lambda/closure/"
                      f"pandas objects are forbidden in a pure-data bundle)")


def dump_bundle(bundle: dict, path):
    validate_bundle(bundle)
    joblib.dump(bundle, path, protocol=5, compress=3)


def load_bundle(path):
    return joblib.load(path)
