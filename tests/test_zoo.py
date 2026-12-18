"""The zoo example: a preference loss matches an independent optimisation,
and a sampled policy-gradient method improves the policy."""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import scipy.optimize as so  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "zoo"


@pytest.fixture(scope="module")
def data():
    if not (EX / "data.npz").exists():
        subprocess.run([sys.executable, str(EX / "make_data.py")], check=True)
    with np.load(EX / "data.npz") as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def test_dpo_loss_matches_scipy(data):
    p = sel.load(EX / "preference.sel", data)
    W = np.asarray(p.run("dpo")["W"])
    lp0 = data["zoo_W0"] - logsumexp(data["zoo_W0"], axis=1, keepdims=True)
    c, w, l = data["zoo_pc"], data["zoo_pw"], data["zoo_pl"]

    def loss(x):
        Wx = x.reshape(data["zoo_C"], data["zoo_K"])
        lp = Wx - logsumexp(Wx, axis=1, keepdims=True)
        m = 0.3 * ((lp - lp0)[c, w] - (lp - lp0)[c, l])
        return float(np.mean(np.logaddexp(0.0, -m)))

    ref = so.minimize(loss, np.zeros(data["zoo_C"] * data["zoo_K"]),
                      method="L-BFGS-B", options={"maxiter": 2000})
    assert loss(W.ravel()) - ref.fun < 1e-4
    # DPO's policy beats the reference on true reward
    pi = np.exp(W - logsumexp(W, axis=1, keepdims=True))
    pi0 = np.exp(lp0)
    assert (pi * data["zoo_r"]).sum(1).mean() > (pi0 * data["zoo_r"]).sum(1).mean() + 0.2


def test_grpo_improves_reward(data):
    p = sel.load(EX / "policy_gradient.sel", data)
    curve = np.asarray(p.eval("curveGR"))
    assert curve[-1] > curve[0] + 0.2
