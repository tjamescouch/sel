"""The basic-builtins request: mod, floor, reshape, len, one-argument min/max,
logdet, atan2, erf, log1p, expm1, and the prelude helpers -- each held to its
requested behaviour, to interpreter/compiler agreement, and (for the smooth
ones) to matching gradients. The last test calls every name GUIDE.md's
built-ins table lists, so a documented name that stops working fails here."""
import re
import types
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from scipy import special  # noqa: E402

import sel  # noqa: E402
from sel.compiler import compile_source  # noqa: E402
from sel.parser import ParseError  # noqa: E402
from sel.values import SelError  # noqa: E402

ROOT = Path(__file__).parent.parent


def compiled(src, data=None):
    m = types.ModuleType("m")
    exec(compile(compile_source(src, data or {}, strict=True), "generated", "exec"), m.__dict__)
    return m.program(**(data or {}))


def both(src, name, data=None):
    """Evaluate one definition in the interpreter and the compiled module."""
    pi = np.asarray(sel.Program(src, data=data).eval(name))
    pc = np.asarray(getattr(compiled(src, data), name)())
    assert np.allclose(pi, pc, atol=1e-12), (pi, pc)
    return pi


# ---------------------------------------------------------------- mod, floor

def test_mod_is_floored_and_indexes():
    src = "v : [5]\nw[i] = v[mod(i + 1, n)] - v[i]\nm = mod(0 - 1, 5)"
    data = {"v": np.arange(5.0), "n": 5}
    assert both(src, "w", data).tolist() == [1.0, 1.0, 1.0, 1.0, -4.0]
    assert float(both(src, "m", data)) == 4.0


def test_mod_builds_the_periodic_laplacian():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "turing_reference", ROOT / "examples" / "files" / "turing" / "reference.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    src = "A[i: 0..n-1, j: 0..n-1] = (j = mod(i + 1, n)) * 1.0 + (j = mod(i - 1, n)) - 2 (i = j)"
    assert np.array_equal(both(src, "A", {"n": 48}), ref.laplacian_matrix(48))


def test_floor_keeps_integers_and_rounds_down():
    src = "f = floor(3.7)\ng = floor(0.0 - 1.2)\nh = v[floor(k)]"
    data = {"v": np.arange(5.0), "k": 2}
    assert float(both(src, "f", data)) == 3.0
    assert float(both(src, "g", data)) == -2.0
    assert float(both(src, "h", data)) == 2.0           # an integer stays one, so it indexes


def test_floor_witness_distrusts_its_zero_gradient():
    w = sel.Program("w = @[z: R] (floor(z) - 3)^2").run("w")
    # the note must say a zero gradient means nothing on the steps and point
    # at the solvers that can actually see across them
    assert "piecewise constant" in w.note and "nelder" in w.note


def test_percent_error_names_mod():
    with pytest.raises(ParseError, match=r"mod\(x, n\)"):
        sel.Program("h = x % 3")


# ---------------------------------------------------------------- reshape, len

def test_reshape_roundtrips_and_infers():
    M = np.arange(6.0).reshape(2, 3)
    src = "M : [2, 3]\nr = reshape(flat(M), 2, 3)\nq = reshape(flat(M), 3, -1)"
    assert np.array_equal(both(src, "r", {"M": M}), M)
    assert both(src, "q", {"M": M}).shape == (3, 2)


def test_reshape_mismatch_raises_on_both_paths():
    src = "v : [5]\nb = reshape(v, 2, 3)"
    data = {"v": np.arange(5.0)}
    with pytest.raises(SelError, match="do not fit"):
        sel.Program(src, data=data).eval("b")
    with pytest.raises(ValueError, match="do not fit"):
        compiled(src, data).b()


def test_reshape_of_a_decision_variable():
    M = np.arange(6.0).reshape(2, 3)
    src = "M : [2, 3]\nw = @[z: [6]] ||reshape(z, 2, 3) - M||^2"
    w = sel.Program(src, data={"M": M}).run("w")
    assert w.converged is True
    assert np.allclose(np.asarray(w.value), M.ravel(), atol=1e-8)


def test_len_is_static_enough_for_ranges():
    src = "v : [5]\nl = len(v)\nr[i: 0..len(v)-1] = v[i] + 1"
    data = {"v": np.arange(5.0)}
    assert int(both(src, "l", data)) == 5
    assert both(src, "r", data).tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]


# ---------------------------------------------------------------- min, max

def test_one_argument_min_max_reduce():
    src = ("v : [4]\nmx = max(v)\nmn = min(v)\n"
           "e = max(v, 2.5)\ns = min(1.0, 2.0)")
    data = {"v": np.array([3.0, 1.0, 4.0, 1.5])}
    assert float(both(src, "mx", data)) == 4.0
    assert float(both(src, "mn", data)) == 1.0
    assert both(src, "e", data).tolist() == [3.0, 2.5, 4.0, 2.5]   # two args: elementwise
    assert float(both(src, "s", data)) == 1.0


# ---------------------------------------------------------------- numerical

def test_numerical_functions_match_scipy():
    src = ("at = atan2(0.0 - 1.0, 0.0 - 1.0)\nef = erf(0.7)\n"
           "l1 = log1p(1e-9)\ne1 = expm1(1e-9)\nld = logdet(S)")
    data = {"S": np.array([[2.0, 0.3], [0.3, 1.0]])}
    assert float(both(src, "at", data)) == pytest.approx(np.arctan2(-1, -1), abs=1e-15)
    assert float(both(src, "ef", data)) == pytest.approx(special.erf(0.7), abs=1e-15)
    assert float(both(src, "l1", data)) == pytest.approx(np.log1p(1e-9), abs=1e-24)
    assert float(both(src, "e1", data)) == pytest.approx(np.expm1(1e-9), abs=1e-24)
    assert float(both(src, "ld", data)) == pytest.approx(
        np.log(np.linalg.det(data["S"])), abs=1e-14)
    # a non-positive determinant is NaN, not a silently dropped sign
    bad = sel.Program("ld = logdet(S)", data={"S": np.array([[1.0, 0.0], [0.0, -1.0]])})
    assert np.isnan(float(bad.eval("ld")))


def test_gradients_match_between_paths():
    # '[x] through each smooth new function, interpreter vs compiled
    src = ("g1 = \\x. '[x] erf(x)\ng2 = \\x. '[x] atan2(x, 0.5)\n"
           "g3 = \\x. '[x] log1p(x)\ng4 = \\x. '[x] expm1(x)")
    for name, exact in [("g1", 2 / np.sqrt(np.pi) * np.exp(-0.49)),
                        ("g2", 0.5 / (0.7 ** 2 + 0.25)),
                        ("g3", 1 / 1.7), ("g4", np.exp(0.7))]:
        pi = sel.Program(src + f"\nv = {name}(0.7)").eval("v")
        pc = compiled(src + f"\nv = {name}(0.7)").v()
        assert float(np.asarray(pi)) == pytest.approx(exact, rel=1e-12)
        assert float(np.asarray(pc)) == pytest.approx(exact, rel=1e-12)


def test_logdet_selection_finds_the_inverse():
    # min tr(PS) - logdet(P) over SYMMETRIC P: the minimiser is inv(S); this
    # also pins the line-search fix -- the first trial step leaves the
    # positive-definite cone, and the cliff must backtrack, not stall
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    src = ("S : [2, 2]\n"
           "w = @[q: [3]] sum(P * S) - logdet(P)\n"
           "  where P = [[q[0], q[2]], [q[2], q[1]]]\n"
           "w via lbfgs start q: q0")
    w = sel.Program(src, data={"S": S, "q0": np.array([1.0, 1.0, 0.0])}).run("w")
    inv = np.linalg.inv(S)
    assert w.converged is True
    assert np.allclose(np.asarray(w["q"]), [inv[0, 0], inv[1, 1], inv[0, 1]], atol=1e-7)


def test_logdet_over_a_full_matrix_is_an_honest_saddle():
    # over an unconstrained square matrix the same objective is unbounded
    # along rotations (det(I + tJ) = 1 + t^2), so inv(S) is a saddle there --
    # the witness must say so rather than certify it
    S = np.array([[2.0, 0.3], [0.3, 1.0]])
    src = ("S : [2, 2]\nS0 : [2, 2]\n"
           "w = @[P: [2, 2]] sum(P * S) - logdet(P)\nw via lbfgs start P: S0")
    w = sel.Program(src, data={"S": S, "S0": np.eye(2)}).run("w")
    assert np.allclose(np.asarray(w["P"]), np.linalg.inv(S), atol=1e-6)
    assert w.converged is False
    assert "saddle" in w.note


# ---------------------------------------------------------------- prelude

def test_prelude_helpers_match_numpy():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    src = ("a : [4]\ne = eye(3)\nd = diag(a)\nt = trace(diag(a))\n"
           "o = outer(a, a)\nc = cumsum(a)\nr = roll(a, 1)\n"
           "tn = tan(0.5)\nch = cosh(0.5)\nsh = sinh(0.5)")
    data = {"a": a}
    assert np.array_equal(both(src, "e", data), np.eye(3))
    assert np.array_equal(both(src, "d", data), np.diag(a))
    assert float(both(src, "t", data)) == 10.0
    assert np.array_equal(both(src, "o", data), np.outer(a, a))
    assert np.array_equal(both(src, "c", data), np.cumsum(a))
    assert np.array_equal(both(src, "r", data), np.roll(a, 1))
    assert float(both(src, "tn", data)) == pytest.approx(np.tan(0.5), abs=1e-15)
    assert float(both(src, "ch", data)) == pytest.approx(np.cosh(0.5), abs=1e-15)
    assert float(both(src, "sh", data)) == pytest.approx(np.sinh(0.5), abs=1e-15)


# ---------------------------------------------------------------- the GUIDE table

DATA = {"v": np.array([1.0, 2.0, 3.0]), "M": np.arange(6.0).reshape(2, 3),
        "S": np.array([[2.0, 0.3], [0.3, 1.0]]), "p": np.array([0.2, 0.3, 0.5]),
        "x2": np.array([0.4, 0.6]), "t": np.array([1.0, 2.0, 3.0, 4.0])}
SAMPLES = {
    # elementwise
    **{n: f"y = {n}(0.4)" for n in ["exp", "log", "sqrt", "abs", "sign", "sin", "cos",
                                    "tanh", "sigmoid", "relu", "softplus", "erf",
                                    "log1p", "expm1", "floor"]},
    "clip": "y = clip(v, 1.5, 2.5)", "atan2": "y = atan2(1.0, 2.0)",
    "mod": "y = mod(7, 3)", "select": "y = select(v >= 2.0, v, 0 v)",
    # reductions
    **{n: f"y = {n}(v)" for n in ["sum", "prod", "mean", "min", "max", "std", "var",
                                  "logsumexp", "top"]},
    # learning
    "softmax": "y = softmax(v)", "xent": "y = xent(v, 1)", "norm": "y = norm(v)",
    "onehot": "y = onehot(1, 4)", "flat": "y = flat(M)", "standard": "y = standard(M)",
    "H": "y = H(p)", "sg": "y = sg(v)",
    # tensors
    "topk": "y = topk(v, 2)", "sort": "y = sort(v)", "concat": "y = concat(v, v)",
    "reshape": "y = reshape(flat(M), 3, 2)", "len": "y = len(v)",
    "logdet": "y = logdet(S)", "transpose": "y = transpose(M)",
    # prelude
    "eye": "y = eye(3)", "diag": "y = diag(v)", "trace": "y = trace(diag(v))",
    "outer": "y = outer(v, v)", "cumsum": "y = cumsum(v)", "roll": "y = roll(v, 1)",
    "tan": "y = tan(0.4)", "cosh": "y = cosh(0.4)", "sinh": "y = sinh(0.4)",
    # calculus
    "dx": "y = dx(\\a b. a^2 b)(0.3, 0.7)", "dy": "y = dy(\\a b. a^2 b)(0.3, 0.7)",
    "lap": "y = lap(\\a b. a^2 + b^2)(0.3, 0.7)",
    "lap3": "y = lap3(\\a b c. a^2 + b^2 + c^2)(0.3, 0.7, 0.2)",
    "div": "y = div(\\a b. [a, b])(0.3, 0.7)",
    "div3": "y = div3(\\a b c. [a, b, c])(0.3, 0.7, 0.2)",
    "curl": "y = curl(\\a b. [0 - b, a])(0.3, 0.7)",
    # combinators
    "map": "y = map(\\r. sum(r)) M", "par": ("lin(n, m) ? W[m, n], b[m] = \\x. W x + b\n"
            "g = par(2, lin(3, 2))\nfit = @ ||g v - t||^2\nfit via lbfgs"),
    # arrays
    "zeros": "y = zeros(2, 3)", "ones": "y = ones(2)",
    "linspace": "y = linspace(0, 1, 5)", "logspace": "y = logspace(0, 2, 3)",
    # distributions
    "N": "y = E[z ~ N(0, 1)] z^2", "U": "y = E[z ~ U(0, 1)] z",
    "KL": "y = KL(N(0, 1), N(1, 2))", "draw": "P = %[a; 1.0] p[a]\ny = draw(P, 4)",
    # random streams
    "rng": "y = rng(7, 3)", "rngstep": "y = rngstep(rng(7, 3))", "rngunit": "y = rngunit(rng(7, 3))",
    # constants
    "inf": "y = 1.0 / inf", "pi": "y = cos(pi)",
}
# the Data row's loaders (text, csv, npz, corpus, windows, ...) read files;
# they are exercised all over the suite and are not sampled here
UNSAMPLED = {"corpus", "text", "csv", "npz", "images", "data", "windows", "vocab",
             "train", "test", "inputs", "targets", "rows", "classes", "column"}


def guide_table_names():
    guide = (ROOT / "GUIDE.md").read_text()
    section = guide.split("## 12. Built-in functions")[1].split("\n## ")[0]
    names = set()
    for span in re.findall(r"`([^`]+)`", section):
        tokens = span.split()
        if all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t) for t in tokens):
            names.update(tokens)
            continue
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\(", span)
        if m:
            names.add(m.group(1))
    # via grid / via nelder in the floor row are solvers, not functions
    return names - {"via", "st", "where", "grid", "nelder"}


def test_every_name_in_the_guide_table_runs():
    names = guide_table_names()
    assert names, "the GUIDE built-ins table was not found"
    missing = names - set(SAMPLES) - UNSAMPLED
    assert not missing, f"GUIDE lists {sorted(missing)} but this test has no sample for them"
    for name in sorted(names & set(SAMPLES)):
        try:
            p = sel.Program(SAMPLES[name], data=DATA)
            if "fit via" in SAMPLES[name]:
                assert p.run("fit").converged
            else:
                arr = np.asarray(p.ev.value(p.eval("y")))
                assert np.all(np.isfinite(arr) | np.isnan(arr))
        except Exception as err:
            raise AssertionError(f"GUIDE lists '{name}' but its sample fails: {err}") from err


def test_index_shielded_mod_is_not_a_kink():
    # mod wrapping a bound index (the request's main use) leaves the
    # objective smooth in the unknown: no piecewise-constant warning
    src = ("v : [5]\n"
           "w = @[u: [5]] +[i] (u[mod(i + 1, 5)] - v[i])^2")
    w = sel.Program(src, data={"v": np.arange(5.0)}).run("w")
    assert w.converged is True
    assert "piecewise" not in w.note


def test_clamp_limits_both_ends():
    # requested twice from circuit work (diode laws, gate models)
    import sel
    p = sel.Program("y[i: 0..2] = clamp(x[i], -1.0, 2.0)\nx = [-3.0, 0.5, 7.0]\n")
    assert np.allclose(np.asarray(p.eval("y")), [-1.0, 0.5, 2.0])
