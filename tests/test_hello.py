"""The hello-world programs, the standard-corpus loader, and chunked expectations.

Everything here runs offline: the corpus registry is pointed at a local file.
The one test that downloads Tiny Shakespeare is marked `network`.
"""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
import sel.data  # noqa: E402
import sel.evaluator  # noqa: E402
from sel import Program, SelError, load  # noqa: E402
from sel.compiler import compile_file  # noqa: E402

HELLO = Path(__file__).parent.parent / "examples" / "files" / "hello"


def markov(n=30000, seed=0):
    r = np.random.default_rng(seed)
    alphabet = list("abcde \n")
    P = r.dirichlet(np.ones(len(alphabet)) * 0.4, size=len(alphabet))
    s = [0]
    for _ in range(n):
        s.append(r.choice(len(alphabet), p=P[s[-1]]))
    return "".join(alphabet[i] for i in s)


@pytest.fixture
def fake_shakespeare(tmp_path, monkeypatch):
    """Point corpus("tinyshakespeare") at a local Markov text, via file:// and a real checksum."""
    src = tmp_path / "src.txt"
    src.write_text(markov())
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    monkeypatch.setitem(sel.data.CORPORA, "tinyshakespeare",
                        {"url": src.as_uri(), "sha256": digest, "about": "test"})
    monkeypatch.setenv("SEL_CACHE", str(tmp_path / "cache"))
    return src, digest


def module_from(code, tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_text(code)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bigram_entropy(ids, V):
    """Minimum of mean xent over bigrams: the empirical conditional entropy."""
    counts = np.zeros((V, V))
    np.add.at(counts, (ids[:, 0], ids[:, 1]), 1)
    cond = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    return -np.mean(np.log(cond[ids[:, 0], ids[:, 1]]))


# ---------------------------------------------------------------- corpus loader

def test_corpus_downloads_once_checks_and_caches(fake_shakespeare, tmp_path):
    src, _ = fake_shakespeare
    C = Program('C = corpus("tinyshakespeare")')["C"]
    assert C.decode(C.ids[:50]) == src.read_text()[:50]
    cached = tmp_path / "cache" / "tinyshakespeare.txt"
    assert cached.read_bytes() == src.read_bytes()
    src.unlink()                                    # second load must not touch the "network"
    assert len(Program('C = corpus("tinyshakespeare")')["C"].ids) == len(C.ids)


def test_corpus_rejects_bad_checksum(fake_shakespeare, tmp_path, monkeypatch):
    src, _ = fake_shakespeare
    monkeypatch.setitem(sel.data.CORPORA, "tinyshakespeare",
                        {"url": src.as_uri(), "sha256": "0" * 64, "about": "test"})
    with pytest.raises(SelError, match="checksum"):
        Program('C = corpus("tinyshakespeare")')["C"]
    assert not (tmp_path / "cache" / "tinyshakespeare.txt").exists()


def test_corpus_unknown_name_and_offline_errors_are_clear(fake_shakespeare, tmp_path, monkeypatch):
    with pytest.raises(SelError, match="unknown corpus 'nope'"):
        Program('C = corpus("nope")').eval("C")
    monkeypatch.setitem(sel.data.CORPORA, "tinyshakespeare",
                        {"url": (tmp_path / "missing.txt").as_uri(), "sha256": "0" * 64, "about": ""})
    with pytest.raises(SelError, match="could not download"):
        Program('C = corpus("tinyshakespeare")')["C"]


# ---------------------------------------------------------------- hello world

def test_hello_bigram_reaches_count_model_and_compiles_identically(fake_shakespeare, tmp_path):
    p = load(HELLO / "shakespeare.sel")
    w = p.run("fit")
    C, Dtr = p["C"], p["Dtr"]
    V = len(C.vocab)
    rows = np.stack([np.asarray(a) for a in Dtr.take(np.arange(Dtr.n))], 1).reshape(-1, 2)
    assert w.objective == pytest.approx(bigram_entropy(rows, V), abs=0.02)
    loss = float(p.eval("loss"))

    m = module_from(compile_file(HELLO / "shakespeare.sel", {}), tmp_path, "hello_c")
    m.CORPORA["tinyshakespeare"] = (sel.data.CORPORA["tinyshakespeare"]["url"],
                                   sel.data.CORPORA["tinyshakespeare"]["sha256"])
    ns = m.program()
    _, info = ns.fit_solve()
    assert info["objective"] == pytest.approx(w.objective, rel=1e-9)
    assert float(ns.loss()) == pytest.approx(loss, rel=1e-9)


def test_program_fn_exposes_trained_model(fake_shakespeare):
    p = load(HELLO / "shakespeare.sel")
    p.run("fit", via="adam(0.05, 50) batch 64")
    model = p.fn("model")
    logits = np.asarray(model(3))
    assert logits.shape == (len(p["C"].vocab),)
    np.testing.assert_allclose(logits, np.asarray(p.eval("model 3")))


# ---------------------------------------------------------------- large data sets

def test_chunked_expectation_matches_vectorised_value_and_gradient(monkeypatch):
    r = np.random.default_rng(3)
    X, y = r.normal(size=(1000, 4)), r.normal(size=1000)
    src = "D = data(X, y)\nfit = @ E[(x, t) ~ D] (t - tanh(x . ?w))^2\n"

    def solve():
        return Program(src, data=dict(X=X, y=y)).run("fit")

    plain = solve()
    monkeypatch.setattr(sel.evaluator, "CHUNK_ROWS", 100)
    monkeypatch.setattr(sel.evaluator, "CHUNK", 64)        # 1000 rows: chunks with a remainder
    chunked = solve()
    assert chunked.objective == pytest.approx(plain.objective, rel=1e-12)
    np.testing.assert_allclose(chunked["w"], plain["w"], atol=1e-10)


# ---------------------------------------------------------------- the real thing

@pytest.mark.network
def test_tiny_shakespeare_bigram(tmp_path_factory):
    try:
        sel.data.fetch("tinyshakespeare")
    except SelError as err:
        pytest.skip(str(err))
    p = load(HELLO / "shakespeare.sel")
    assert len(p["C"].ids) == 1115394 and len(p["C"].vocab) == 65
    p.run("fit")
    # the count-based bigram gets 2.515 on this split (contiguous since the
    # SEL-7 fix: the test tail is the end of the corpus, not a leaky shuffle;
    # the trained model's 2.498 beats the unsmoothed counts there)
    assert float(p.eval("loss")) < 2.51


def test_compiled_chunked_expectation_matches_interpreter(tmp_path):
    from sel.compiler import compile_source
    r = np.random.default_rng(3)
    X, y = r.normal(size=(1000, 4)), r.normal(size=1000)
    src = "D = data(X, y)\nfit = @ E[(x, t) ~ D] (t - tanh(x . ?w))^2\n"
    w = Program(src, data=dict(X=X, y=y)).run("fit")
    m = module_from(compile_source(src, dict(X=X, y=y)), tmp_path, "chunk_c")
    m.CHUNK_ROWS, m.CHUNK = 100, 64
    params, info = m.program(X=X, y=y).fit_solve()
    assert info["objective"] == pytest.approx(w.objective, rel=1e-10)
    np.testing.assert_allclose(params["w"], w["w"], atol=1e-8)
