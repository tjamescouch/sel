"""Data loading and stochastic training, end to end, with files on disk."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
PIL = pytest.importorskip("PIL")

from sel import Program, SelError, load  # noqa: E402
from sel.data import read_text  # noqa: E402


@pytest.fixture
def markov_text(tmp_path):
    """20,000 characters from a known Markov chain over 'abcd '."""
    r = np.random.default_rng(0)
    alphabet = list("abcd ")
    P = r.dirichlet(np.ones(5) * 0.5, size=5)
    s = [0]
    for _ in range(20000):
        s.append(r.choice(5, p=P[s[-1]]))
    path = tmp_path / "corpus.txt"
    path.write_text("".join(alphabet[i] for i in s))
    return path


def conditional_entropy(ids):
    V = ids.max() + 1
    counts = np.zeros((V, V))
    np.add.at(counts, (ids[:-1], ids[1:]), 1)
    p = counts / counts.sum()
    cond = counts / counts.sum(1, keepdims=True)
    return -np.sum(p[counts > 0] * np.log(cond[counts > 0]))


BIGRAM = """
C     = text("corpus.txt")
V     = vocab(C)
D     = windows(C, 1)
tab(v) ? Wt[v, v] = \\c. Wt[c]
model = tab(V)
fit   = @ E[(x, y) ~ D] xent(model x, y)
"""


def test_text_corpus_and_windows(markov_text):
    C = read_text(markov_text)
    assert len(C.vocab) == 5 and C.decode(C.encode("ab ba")) == "ab ba"
    p = Program('C = text("corpus.txt")\nD = windows(C, 4)\nV = vocab(C)', base_dir=str(markov_text.parent))
    assert p.eval("V") == 5
    D = p["D"]
    x, y = D.take(np.arange(3))
    np.testing.assert_array_equal(x[:, 1:], y[:, :-1])          # y is x shifted by one


def test_bigram_model_reaches_conditional_entropy_full_batch_and_minibatch(markov_text):
    H = conditional_entropy(read_text(markov_text).ids)
    base = str(markov_text.parent)
    exact = Program(BIGRAM + "fit via lbfgs\n", base_dir=base).run("fit")
    assert exact.objective == pytest.approx(H, abs=1e-4)
    sgd = Program(BIGRAM + "fit via adam(0.1, 1500) batch 256\n", base_dir=base).run("fit")
    assert sgd.objective == pytest.approx(H, abs=0.01)
    assert "minibatches of 256" in sgd.note


def test_minibatch_sgd_on_regression_approaches_least_squares():
    r = np.random.default_rng(1)
    X = r.normal(size=(5000, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.1 * r.normal(size=5000)
    w = Program("""
D   = data(X, y)
fit = @ E[(x, t) ~ D] (t - x . ?w)^2
fit via sgd(0.01, 3000) batch 32
""", data=dict(X=X, y=y)).run("fit")
    np.testing.assert_allclose(w["w"], np.linalg.lstsq(X, y, rcond=None)[0], atol=0.02)


@pytest.fixture
def image_folder(tmp_path):
    from PIL import Image
    r = np.random.default_rng(2)
    for cls, centre in (("dark", 0.1), ("light", 0.9)):
        d = tmp_path / "imgs" / cls
        d.mkdir(parents=True)
        for k in range(40):
            a = np.clip(0.5 + 0.25 * r.normal(size=(12, 12)), 0, 1)
            a[3:9, 3:9] = centre + 0.05 * r.normal(size=(6, 6))
            Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L").save(d / f"{k}.png")
    return tmp_path


def test_image_folder_classifier(image_folder):
    (image_folder / "clf.sel").write_text("""
I   = images("imgs", 8)
Dtr = train(I, 0.75)
Dte = test(I, 0.75)
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
clf = flat >> lin(64, 2)
fit = @ E[(x, y) ~ Dtr] xent(clf x, y)
fit via adam(0.05, 300) batch 16
acc = E[(x, y) ~ Dte] (top(clf x) = y)
""")
    p = load(image_folder / "clf.sel")
    I = p["I"]
    assert I.arrays[0].shape == (80, 8, 8) and I.classes == ["dark", "light"]
    assert 0.0 <= float(I.arrays[0].min()) and float(I.arrays[0].max()) <= 1.0
    p.run("fit")
    assert p.eval("acc") == 1.0
    assert p.eval("rows(Dte)") == 20


def test_csv_with_text_column_and_slicing(tmp_path):
    (tmp_path / "t.csv").write_text("a,b,kind\n1,2,x\n3,4,y\n5,6,x\n")
    p = Program('T = csv("t.csv")\nk = column(T, 2)\nS = T[0..1]', base_dir=str(tmp_path))
    np.testing.assert_array_equal(p.eval("T")[:, :2], [[1, 2], [3, 4], [5, 6]])
    np.testing.assert_array_equal(p.eval("k"), [0, 1, 0])
    assert p.eval("S").shape == (2, 3)


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(SelError, match="no such file"):
        Program('C = text("nope.txt")', base_dir=str(tmp_path)).eval("C")
