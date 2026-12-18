"""The slow-pathway example: the bootstrap, pinned on a short run."""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "slowrl"
# every example ships a `reference` module; seed sys.modules with THIS
# example's while run.py imports, and restore after, so whichever
# example test ran first in the process does not win (CI, rest bucket)
_rspec = importlib.util.spec_from_file_location("slowrl_reference",
                                                here / "reference.py")
reference = importlib.util.module_from_spec(_rspec)
_rspec.loader.exec_module(reference)
_saved = sys.modules.get("reference")
sys.modules["reference"] = reference
try:
    _spec = importlib.util.spec_from_file_location("slowrl_run", here / "run.py")
    run_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(run_mod)
finally:
    if _saved is not None:
        sys.modules["reference"] = _saved
    else:
        sys.modules.pop("reference", None)


def test_the_slow_pathway_bootstraps_in_four_rounds():
    if not (here / "duallag.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    hist, pi, weights, valid = run_mod.run(rounds=4, seed=0)

    # the reward field is flat while the predictor ignores routing,
    # then its spread explodes once routing becomes consequential
    rstd = [h["rstd"] for h in hist]
    assert rstd[0] < 0.01
    assert max(rstd) > 25 * rstd[0]

    # self-generated reward alone carries the pair off the plateau
    assert hist[0]["test"] > 1.3
    assert hist[-1]["test"] < 1.0

    # and the policy moved toward the block holding the far source
    assert hist[-1]["pi_oracle"] > hist[0]["pi_oracle"] + 0.02

    # F86: the loss falls under a FROZEN uniform policy too (the soft
    # mixture already feeds the predictor); the RL's own, controlled
    # effect is the policy's concentration, which the control lacks
    control, *_ = run_mod.run(rounds=4, seed=0, lr_pi=0.0)
    assert control[-1]["test"] < 1.0
    assert abs(control[-1]["pi_oracle"] - control[0]["pi_oracle"]) < 1e-9
    assert hist[-1]["pi_oracle"] > control[-1]["pi_oracle"] + 0.02

    # the reward evaluations stand on a frozen predictor: numpy
    # replica of the one-hot forward pass matches the published model
    import sel
    one = np.zeros((run_mod.L, run_mod.K))
    one[:, 2] = 1.0
    src = (here / "slowrl.sel").read_text()
    pb = sel.Program(run_mod.freeze(src, weights), data={"PI": one},
                     base_dir=str(here), seed=0)
    pb.run("fit", start=weights)
    s = reference.encode((here / "duallag.txt").read_text())
    idx = s[5000:5000 + run_mod.L]
    gap = float(np.max(np.abs(
        reference.forward(weights, one, idx)
        - np.asarray(pb.fn("net")(np.asarray(idx, dtype=np.int32))))))
    assert gap < 1e-9, gap
