"""Newton's nose cone: the example's own solve/check pair -- exact 1685
drag and flat-nose radius, the emergent 45-degree shoulder, and the
textbook alternatives it beats."""
import importlib.util
import pathlib
import sys

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "nosecone"


def test_the_cone_finds_newtons_flat_nose_and_shoulder():
    sys.path.insert(0, str(EX))
    try:
        spec = importlib.util.spec_from_file_location("nosecone_run", EX / "run.py")
        run = importlib.util.module_from_spec(spec)
        sys.modules["nosecone_run"] = run
        spec.loader.exec_module(run)
        out = run.solve()
        run.check(out)
    finally:
        sys.path.remove(str(EX))
