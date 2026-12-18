"""The plain-gate vs Schmitt-trigger example: both solves converge (the
trigger staged from the plain solution), both match scipy, the chatter
and hysteresis-threshold claims hold."""
import importlib.util
import pathlib
import sys

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "schmitt"


def test_the_trigger_snaps_once_and_the_plain_gate_bounces():
    sys.path.insert(0, str(EX))
    try:
        spec = importlib.util.spec_from_file_location("schmitt_run", EX / "run.py")
        run = importlib.util.module_from_spec(spec)
        sys.modules["schmitt_run"] = run
        spec.loader.exec_module(run)
        out = run.solve()
        run.check(out)
    finally:
        sys.path.remove(str(EX))
