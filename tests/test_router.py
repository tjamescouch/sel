"""The routed-attention example: every README claim, pinned."""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "router"
_spec = importlib.util.spec_from_file_location("router_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    if not (here / "duallag.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    return reference.encode((here / "duallag.txt").read_text())


def test_the_corpus_is_what_the_readme_says(corpus):
    # one token of context is worthless; both lags together are the rule
    assert reference.cond_entropy(corpus, (1,)) > 1.38
    assert abs(reference.cond_entropy(corpus, reference.LAGS) - 0.3488) < 0.02


def test_routing_beats_pooling_and_matches_its_numpy_replica(corpus):
    p = sel.Program((here / "router.sel").read_text(), base_dir=str(here))
    w = p.run("fit")
    p.run("fitp")
    loss = float(np.asarray(p.eval("loss")))
    lossp = float(np.asarray(p.eval("lossp")))
    assert loss < 1.05                      # the far lag is retrieved
    assert loss < lossp - 0.03              # pooling is the bottleneck

    # the solved model equals an independent numpy forward pass
    idx = corpus[5000:5000 + reference.L]
    gap = float(np.max(np.abs(
        reference.route_forward(w.values, idx)
        - np.asarray(p.fn("net")(np.asarray(idx, dtype=np.int32))))))
    assert gap < 1e-9

    # the routing map explains the loss profile position by position
    rm = reference.route_map(w.values, corpus, range(18000, 18100))
    pp = np.asarray(p.eval("picture"), dtype=float)
    hit = [i for i in range(9, reference.L)
           if rm[i, reference.oracle_block(i)] > 0.5]
    miss = [i for i in range(9, reference.L)
            if rm[i, reference.oracle_block(i)] <= 0.5]
    assert len(hit) >= 8
    assert max(pp[hit]) < 0.6          # right block -> near-oracle loss
    assert all(pp[i] > 0.95 for i in miss)   # wrong block -> near chance

    # routing is already hard: top-1 temperature changes nothing
    hard_w = {k: np.asarray(v) for k, v in w.values.items()}
    hard_w["route0.log_tc"] = np.array([np.log(0.01 / np.sqrt(reference.DK))])
    src = (here / "router.sel").read_text().replace(
        "fit via adam(0.01, 2000) batch 32", "fit via adam(0.0, 1) batch 32", 1)
    p2 = sel.Program(src, base_dir=str(here))
    p2.run("fit", start=hard_w)
    assert abs(float(np.asarray(p2.eval("loss"))) - loss) < 1e-3


def test_routing_beats_pooling_on_every_seed(corpus):
    # the README's reliability claim, as a per-seed COMPARISON: pooling
    # also lands under 1.05 on other seeds, so the old absolute bar
    # could not notice routing losing its edge (F87)
    src = (here / "router.sel").read_text()
    for seed in (0, 1, 2):
        p = sel.Program(src, base_dir=str(here), seed=seed)
        p.run("fit")
        p.run("fitp")
        loss = float(np.asarray(p.eval("loss")))
        lossp = float(np.asarray(p.eval("lossp")))
        assert loss < 1.05, seed
        assert loss < lossp - 0.02, (seed, loss, lossp)
