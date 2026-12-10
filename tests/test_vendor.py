# Copyright 2025 Marvin van Aalst, Anna Matuszyńska

"""The solvers in c/vendor must be exactly what mxl-solvers' vendor.sh copied.

Fix solvers in https://github.com/Computational-Biology-Aachen/mxl-solvers and re-run
its scripts/vendor.sh, rather than editing the copies here.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

VENDOR = Path(__file__).parents[1] / "c" / "vendor"
# mxl-solvers' op-tree conformance vectors (tests/test_op_tree.py)
VECTORS = Path(__file__).parent / "vendor"


def _manifest(root: Path = VENDOR) -> dict[str, str]:
    lines = (root / "VENDORED").read_text().splitlines()
    return {
        name: digest
        for digest, name in (line.split() for line in lines if line and not line.startswith("#"))
    }


def test_vendored_solvers_are_unmodified() -> None:
    manifest = _manifest()
    actual = {
        p.relative_to(VENDOR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in VENDOR.rglob("*")
        if p.is_file() and p.name != "VENDORED"
    }
    assert actual == manifest


def test_vendored_vectors_are_unmodified() -> None:
    actual = {
        p.relative_to(VECTORS).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in VECTORS.rglob("*")
        if p.is_file() and p.name != "VENDORED"
    }
    assert actual == _manifest(VECTORS)
