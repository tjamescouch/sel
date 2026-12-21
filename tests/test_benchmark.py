"""examples/files/benchmark: every example is either timed against its
reference or listed with the reason it cannot be, and the cheapest cases
run end to end (both sides, fresh processes) and agree."""
import json
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("scipy")
FILES = pathlib.Path(__file__).parent.parent / "examples" / "files"
BENCH = FILES / "benchmark"
sys.path.insert(0, str(BENCH))
import cases  # noqa: E402


def test_every_example_is_timed_or_says_why_not():
    examples = {p.name for p in FILES.iterdir() if p.is_dir()
                and p.name not in ("benchmark", "__pycache__")}
    timed = {cases.EXAMPLE.get(n, n) for n in cases.CASES}
    assert timed <= examples, timed - examples
    assert set(cases.NOT_COMPARED) <= examples, set(cases.NOT_COMPARED) - examples
    assert not timed & set(cases.NOT_COMPARED), timed & set(cases.NOT_COMPARED)
    assert examples == timed | set(cases.NOT_COMPARED), examples - timed - set(cases.NOT_COMPARED)


@pytest.mark.parametrize("name", ["ring", "lqr", "momentum"])
def test_both_sides_agree(name):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(FILES.parent.parent / "src"), os.environ.get("PYTHONPATH", "")]))
    out = {}
    for side in ("sel", "ref"):
        r = subprocess.run([sys.executable, str(BENCH / "bench.py"), "cell", name, side],
                           capture_output=True, text=True, env=env, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        out[side] = json.loads(r.stdout.strip().splitlines()[-1])
        assert out[side]["cold"] >= out[side]["warm"] > 0
    verdict = cases.CASES[name].agree(out["sel"]["answer"], out["ref"]["answer"])
    assert verdict.startswith("agree"), verdict
    assert out["sel"]["hardware"]["jax_backend"]
