#!/usr/bin/env python3
"""OFFLINE GUARD — proves the SCORED path never imports forbidden modules.

The scored path is run.sh -> generate_features.py -> predict.py and everything
reachable under src/ctfx. None of it may import a network / LLM / dashboard
dependency, because the scored environment is offline and deterministic.

Two independent proofs:
  (a) STATIC  — parse predict.py + generate_features.py with `ast`, then walk every
      first-party module they (transitively) import under src/ctfx, collecting every
      imported top-level name. FAIL if any forbidden name appears anywhere.
  (b) DYNAMIC — actually import predict in a clean subprocess and assert the forbidden
      modules are absent from sys.modules after import.

Run from the repo root:
    .venv-scored/bin/python .ci/offline_guard.py
Exit 0 + "OFFLINE GUARD: PASS" on success; exit 1 + offender list on failure.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
CTFX = SRC / "ctfx"

FORBIDDEN = {
    "anthropic",
    "streamlit",
    "plotly",
    "jinja2",
    "requests",
    "urllib3",
    "httpx",
    "openai",
    "boto3",
}

# Entry points of the scored path.
ENTRY_POINTS = [REPO_ROOT / "predict.py", REPO_ROOT / "generate_features.py"]


def _module_to_path(modname: str) -> Path | None:
    """Map a dotted first-party module name (e.g. 'ctfx.ingest.load') to its file
    under src/, returning None if it is not a first-party ctfx module."""
    if not modname or not (modname == "ctfx" or modname.startswith("ctfx.")):
        return None
    rel = modname.replace(".", "/")
    candidates = [SRC / f"{rel}.py", SRC / rel / "__init__.py"]
    for c in candidates:
        if c.exists():
            return c
    return None


def _package_of(path: Path) -> list[str]:
    """Return the dotted package parts a module lives in, for relative-import
    resolution. e.g. src/ctfx/ingest/load.py -> ['ctfx', 'ingest'];
    src/ctfx/core/__init__.py -> ['ctfx', 'core']. Entry-point scripts at the
    repo root (not under src/) have no package -> []."""
    try:
        rel = path.relative_to(SRC).with_suffix("")
    except ValueError:
        return []
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        return parts  # __init__.py: the package IS its own directory
    return parts[:-1]  # a module: its package is the containing directory


def _imports_in_file(path: Path):
    """Yield (forbidden_top_name, [first_party_module_candidates]) for each import.

    forbidden_top_name is the top-level name checked against FORBIDDEN.
    The candidate list holds fully-qualified ctfx.* module names to recurse into;
    for `from pkg import a, b` we include both `pkg` and `pkg.a`, `pkg.b` so that
    submodule imports (e.g. `from ctfx import seeds`, `from .core import bundle`)
    are followed, not just the package __init__."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    pkg_parts = _package_of(path)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                yield top, [alias.name]
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                # Relative import: drop `level-1` trailing package components.
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                full = ".".join(base)
                if node.module:
                    full = f"{full}.{node.module}" if full else node.module
            else:
                full = node.module or ""
            top = full.split(".")[0] if full else ""
            # Recurse into the named module AND each `import X` submodule beneath it.
            candidates = [full] if full else []
            for alias in node.names:
                if full and alias.name != "*":
                    candidates.append(f"{full}.{alias.name}")
            yield top, candidates


def static_scan():
    """Recursively scan the scored path. Returns (offenders, n_modules_scanned)."""
    seen: set[Path] = set()
    offenders: list[tuple[str, str]] = []  # (module_file, forbidden_name)
    queue: list[Path] = [p for p in ENTRY_POINTS if p.exists()]

    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        for top, candidates in _imports_in_file(path):
            if top in FORBIDDEN:
                offenders.append((str(path.relative_to(REPO_ROOT)), top))
            for dotted in candidates:
                child = _module_to_path(dotted)
                if child and child not in seen:
                    queue.append(child)
    return offenders, len(seen)


def dynamic_check() -> tuple[bool, str]:
    """Import predict in a clean subprocess; assert forbidden modules stay unloaded."""
    forbidden_list = ", ".join(repr(m) for m in sorted(FORBIDDEN))
    code = (
        "import sys; sys.path.insert(0, 'src'); "
        "import predict; "
        f"bad=[m for m in ({forbidden_list},) if m in sys.modules]; "
        "assert not bad, 'forbidden modules imported: %r' % bad; "
        "print('dynamic-import-ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0 and "dynamic-import-ok" in proc.stdout
    detail = proc.stdout.strip() + ("\n" + proc.stderr.strip() if proc.stderr.strip() else "")
    return ok, detail


def main() -> int:
    failed = False

    offenders, n_scanned = static_scan()
    if offenders:
        failed = True
        print(f"OFFLINE GUARD: STATIC FAIL — forbidden imports found in {len(offenders)} place(s):")
        for mod_file, name in offenders:
            print(f"  - {mod_file}: imports forbidden module '{name}'")
    else:
        print(f"OFFLINE GUARD: static scan clean ({n_scanned} scored modules, no forbidden imports).")

    ok, detail = dynamic_check()
    if not ok:
        failed = True
        print("OFFLINE GUARD: DYNAMIC FAIL — clean-subprocess import of predict did not pass:")
        print("  " + detail.replace("\n", "\n  "))
    else:
        print("OFFLINE GUARD: dynamic import clean (predict imported, no forbidden modules in sys.modules).")

    if failed:
        return 1
    print("OFFLINE GUARD: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
