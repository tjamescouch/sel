"""examples/files/modern: tied embeddings, rotary positions and grouped-query
attention — held to a plain-numpy forward pass, RoPE's relative-position
property, and the order-2 corpus's information-theoretic bounds."""
import importlib.util
import pathlib
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "modern"
_spec = importlib.util.spec_from_file_location("modern_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


@pytest.fixture(scope="module")
def trained():
    if not (EX / "markov2.txt").exists():
        subprocess.run([sys.executable, str(EX / "make_data.py")], check=True)
    p = sel.load(EX / "modern.sel")
    w = p.run("fit")
    params = {k: np.asarray(w[k]) for k in w.values}
    loss = float(np.asarray(p.eval("loss")))
    return p, params, loss


def cond_entropy(s, order):
    ctx, joint = Counter(), Counter()
    for k in range(order, len(s)):
        c = tuple(int(t) for t in s[k - order:k])
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(m * np.log(m / ctx[c]) for (c, _), m in joint.items()) / n


def test_numpy_forward_pass_agrees(trained):
    p, params, loss = trained
    ids = p["C"].encode((EX / "markov2.txt").read_text())
    X, Y = reference.test_windows(ids, int(np.asarray(p["L"])))
    assert abs(reference.loss(params, X, Y) - loss) < 1e-8


def test_the_embedding_is_tied(trained):
    _, params, _ = trained
    # one matrix embeds and reads out: no separate unembedding anywhere
    assert sorted(k.split(".", 1)[1] for k in params) == \
        ["Em", "W1", "W2", "W3", "Wka", "Wkb", "Wo", "Wqa", "Wqb", "Wv"]


def test_rope_scores_are_relative(trained):
    p, params, _ = trained
    L = int(np.asarray(p["L"]))
    # on a constant input, rotary scores depend only on i - j: every
    # diagonal of every head's pre-mask score matrix is constant
    s = reference.scores(params, np.zeros(L, dtype=int))
    spread = max(float(np.ptp(np.diagonal(s, d, -2, -1), axis=-1).max())
                 for d in range(-(L - 1), L))
    assert spread < 1e-8 * (1 + float(np.ptp(s)))


def test_one_head_locks_one_back_from_the_query(trained):
    # the corpus rule is two back from the TARGET, which is one back from the
    # query: the query's own character already sits in the residual stream,
    # so the locked head attends j = i - 1, not i - 2
    p, params, _ = trained
    ids = p["C"].encode((EX / "markov2.txt").read_text())
    L = int(np.asarray(p["L"]))
    X, _ = reference.test_windows(ids, L)
    dk = params["modern0.Wv"].shape[1]
    att_sum = None
    for x in X[:: max(1, len(X) // 128)]:
        s = reference.scores(params, x)
        future = np.triu(np.ones((L, L), dtype=bool), 1)
        a = reference.softmax((s - 1e9 * future) / np.sqrt(dk))
        att_sum = a if att_sum is None else att_sum + a
    att = att_sum / att_sum.sum(-1, keepdims=True)
    mass1 = [(float(np.mean([att[g, r, i, i - 1] for i in range(1, L)])), g, r)
             for g in range(att.shape[0]) for r in range(att.shape[1])]
    best, g, r = max(mass1)
    assert best > 0.5, mass1
    assert all(int(np.argmax(att[g, r, i])) == i - 1 for i in range(1, L))


def test_beats_bigram_without_leaking_the_future(trained):
    p, _, loss = trained
    ids = p["C"].encode((EX / "markov2.txt").read_text())
    h1, h2 = cond_entropy(ids, 1), cond_entropy(ids, 2)
    # beating the bigram optimum proves attention reaches at least two back;
    # beating the order-2 oracle is what a leaking causal mask would look like
    assert loss < h1 - 0.1
    assert h2 - 0.05 < loss < h2 + 0.25
