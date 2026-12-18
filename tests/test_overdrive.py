"""The op-amp diode soft-clipper: the example's own solve/check pair --
scipy's periodic steady state at three drive levels, the RC closed-form
clean gain, the THD ladder, and the odd-only spectrum."""
import importlib.util
import pathlib
import sys

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "overdrive"


def test_the_overdrive_plays_its_steady_state():
    sys.path.insert(0, str(EX))
    try:
        spec = importlib.util.spec_from_file_location("overdrive_run", EX / "run.py")
        run = importlib.util.module_from_spec(spec)
        sys.modules["overdrive_run"] = run
        spec.loader.exec_module(run)
        out = run.solve()
        run.check(out)
    finally:
        sys.path.remove(str(EX))
