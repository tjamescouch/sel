"""Tests for native `sel.SelMutator` and `via ... >> diloco(eta, mu, H)`."""
from __future__ import annotations

import numpy as np
import pytest

import sel
from sel import SelMutator
from sel.compiler import compile_source

SRC = """
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 (pos[j] - pos[i] > 0)
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
attn(dm) ? Wq[dm, dm] = \\xs. y
  where y[i] = xs[i] + +[j: 0..L-1] Wq norm(xs[j])
block(dm, dh) = attn(dm) >> ffn(dm, dh)
net = block(DM, DH) ** NL
fit = @ E[(x, y) ~ D] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) >> diloco(0.7, 0.9, 100) workers 2 batch 64
"""


def test_zero_energy_is_identity():
    m = SelMutator(SRC)
    assert m.mutate(0.0).source == m.original
    assert m.mutate(0.0).edits == ()


def test_every_mutant_parses_back_to_its_tree():
    m = SelMutator(SRC)
    for mut in m.singles() + m.ladder() + m.sample(0.4, 6):
        assert tuple(sel.parse(mut.source)) == mut.tree
        assert tuple(sel.parse(mut.unicode)) == mut.tree


def test_ladder_is_nested():
    m = SelMutator(SRC, seed=3)
    lad = m.ladder((0.1, 0.3, 0.6, 1.0))
    for lo, hi in zip(lad, lad[1:]):
        assert hi.edits[: len(lo.edits)] == lo.edits
    assert lad[-1].energy == pytest.approx(1.0)


def test_structural_code_is_left_alone():
    m = SelMutator(SRC)
    assert not [s for s in m.sites if s.where in ("pos", "M")]
    full = m.mutate(1.0).source
    assert "0..L - 1" in full or "+[j" not in full
    assert "linspace(0, L - 1, L)" in full


def test_targets_protect_and_ffn_sites():
    assert {s.where for s in SelMutator(SRC, targets=("ffn",)).sites} == {"ffn"}
    assert "ffn" not in {s.where for s in SelMutator(SRC, protect=("ffn",)).sites}
    kinds = sorted(s.kind for s in SelMutator(SRC, targets=("ffn",)).sites)
    assert kinds == ["bypass"] * 2 + ["drop_term"] * 6


def test_perturb_is_opt_in_and_keeps_integers():
    assert not [s for s in SelMutator(SRC).sites if s.kind == "perturb"]
    m = SelMutator(SRC, kinds=("perturb",), targets=("fit",))
    out = m.mutate(1.0).source
    assert "batch 64" in out


def test_native_diloco_b1_equals_b0_and_multiworker_and_compiler_and_mutator():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 4))
    w_true = np.array([1.5, -2.0, 0.5, 3.0])
    Y = X @ w_true + 0.02 * rng.normal(size=(64,))

    base_prog = (
        "D = data(X, Y)\n"
        "fit = @[w: [4]] E[(x, y) ~ D] (w . x - y) ^ 2\n"
    )
    p_b0 = sel.Program(base_prog + "fit via adam(0.05, 60) batch 16 warmup 10 decay cosine\n", data={"X": X, "Y": Y})
    w_b0 = np.asarray(p_b0.run("fit").value)

    # B1: 1 worker with eta=1.0, mu=0.0 across 3 sync rounds (H=20) must reproduce B0 bit-for-bit!
    p_b1 = sel.Program(
        base_prog + "fit via adam(0.05, 60) >> diloco(1.0, 0.0, 20) workers 1 batch 16 warmup 10 decay cosine\n",
        data={"X": X, "Y": Y},
    )
    w_b1 = np.asarray(p_b1.run("fit").value)
    assert np.max(np.abs(w_b1 - w_b0)) < 1e-13

    # D2: 4 workers with outer Nesterov (eta=0.7, mu=0.9, H=10) converges closely to w_true
    d2_src = base_prog + "fit via adam(0.002, 1000) >> diloco(0.7, 0.9, 10) workers 4 batch 16 warmup 20\n"
    p_d2 = sel.Program(d2_src, data={"X": X, "Y": Y})
    w_d2 = np.asarray(p_d2.run("fit").value)
    assert np.linalg.norm(w_d2 - w_true) < 0.05

    # Standalone JAX compiler (`sel.compiler.compile_source`) matches Program to float64 precision!
    code = compile_source(d2_src, data={"X": X, "Y": Y})
    ns: dict = {}
    exec(code, ns)
    mod = ns["program"](X=X, Y=Y)
    w_compiled = np.asarray(mod.fit())
    assert np.max(np.abs(w_compiled - w_d2)) < 1e-13

    # SelMutator `drop_stage` on `via adam(...) >> diloco(...)` drops `diloco(...)` cleanly back to valid `B0`!
    m = SelMutator(d2_src, targets=("fit",), kinds=("drop_stage",), validate=SelMutator.loads(data={"X": X, "Y": Y}, probe="fit"))
    singles = m.singles()
    assert len(singles) == 1
    assert "diloco" not in singles[0].source
    assert "via adam(0.002, 1000)" in singles[0].source
