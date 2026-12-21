"""SEL_CACHE=<directory> keeps compiled code on disk: a second run of the
same program in a fresh process finds it there and gives the same answer."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("jax")

RUN = """
import numpy as np, sel
rng = np.random.default_rng(0)
X = rng.normal(size=(40, 3)); y = X @ np.array([1.0, -2.0, 0.5])
w = sel.Program("fit = @[w: [3]] ||y - X w||^2\\nfit via adam(0.05, 200)",
                data={"X": X, "y": y}).run("fit")
print(repr(float(w.objective)), np.asarray(w["w"]).tolist())
"""


def run(env):
    return subprocess.run([sys.executable, "-c", RUN], env=env, check=True,
                          capture_output=True, text=True).stdout


def test_a_second_run_reuses_the_first_runs_compiled_code(tmp_path):
    plain = {k: v for k, v in os.environ.items() if k != "SEL_CACHE"}
    cached = dict(plain, SEL_CACHE=str(tmp_path / "cache"))
    want = run(plain)
    assert not (tmp_path / "cache").exists()        # off unless asked for
    first = run(cached)
    kept = sorted(p.name for p in (tmp_path / "cache").iterdir())
    assert kept, "nothing was kept"
    second = run(cached)
    assert first == second == want                   # the same numbers, to the bit
    names = sorted(p.name for p in (tmp_path / "cache").iterdir())
    code = lambda ns: [n for n in ns if not n.endswith("-atime")]
    assert code(names) == code(kept), "the second run compiled something new"
