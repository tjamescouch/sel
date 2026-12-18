"""The stories example: the solved transformer agrees logit for logit with
the independent numpy forward pass (examples/files/stories/reference.py), and the
shared normalisation and n-gram yardsticks behave as stated. Runs on
synthetic tokens so no corpus download is needed."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "stories"

_spec = importlib.util.spec_from_file_location("stories_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_sel_model_matches_numpy_forward():
    # the real stories.sel, with the context and net edited down to a tiny
    # instance -- same attention/ffn/mask definitions, a fraction of the jit
    V, L = 70, 32
    rng = np.random.default_rng(5)
    ids = rng.integers(0, V, size=40000).astype(np.int32)
    Xte = np.stack([ids[k:k + L] for k in range(30000, 30640, 160)])
    Yte = np.stack([ids[k + 1:k + L + 1] for k in range(30000, 30640, 160)])
    p = sel.Program((EX / "stories.sel").read_text(),
                    data=dict(Str=ids[:30000], Xte=Xte, Yte=Yte, V=V))
    p = p.edit(L="L = 32",
               net="net = embed(V, 48) >> posenc(L, 48) >> block(48) >> block(48) >> out(48, V)")
    w = p.run("fit", via="adam(0.001, 3) batch 8 measure 32")

    params = {k: np.asarray(v) for k, v in w.values.items() if "." in k}
    sel_loss = float(np.asarray(p.eval("loss")))
    ref_loss = reference.loss(params, Xte, Yte)
    assert abs(sel_loss - ref_loss) < 1e-9

    # and per logit, not just in aggregate
    net = p.fn("net")
    np.testing.assert_allclose(np.asarray(net(Xte[0])),
                               reference.forward(params, Xte[0]), atol=1e-9)


def test_normalize_folds_to_ascii():
    out = reference.normalize("“Hi” — she’s here…"
                              "<|endoftext|>\nA pité.")
    assert out == '"Hi" - she\'s here...\n\nA pite.'
    assert all(ord(c) < 127 for c in out)


def test_ngram_yardstick_recovers_known_entropy():
    # next symbol = previous one, 90% of the time: H = 0.1 ln(0.1/ ... ) known
    rng = np.random.default_rng(0)
    V = 4
    ids = [0]
    for _ in range(200000):
        ids.append(ids[-1] if rng.random() < 0.9 else int(rng.integers(0, V)))
    ids = np.array(ids, dtype=np.int64)
    h = reference.ngram_loss(ids[:150000], ids[150000:], 1, V, alpha=0.01)
    # true conditional entropy of the chain
    stay, move = 0.9 + 0.1 / V, 0.1 / V
    true = -(stay * np.log(stay) + (V - 1) * move * np.log(move))
    assert abs(h - true) < 0.02
