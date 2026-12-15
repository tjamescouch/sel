"""Regression tests for the December 2026 algorithmic stress-test report:
module discovery under gradient binders (BUG-1), the nothing-to-choose error
for inner selections (BUG-2), `where` scope under non-selection binders
(BUG-3), the recurrence-alias error (BUG-4), `samples` on the via line of an
iterated selection (BUG-5), surfacing a recurrence's length error from a
constraint (BUG-6), thunk caching for p.fn loops (BUG-7), and the new surface:
sg(x), explicit recurrence ranges e[t: 0..T], explicit starts, topk / sort /
concat, prelude transpose, and the minimax epigraph hint."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402
from sel.parser import parse  # noqa: E402
from sel.printer import to_ascii  # noqa: E402

X8 = np.linspace(-1.0, 1.0, 8)
Y8 = np.sin(3.0 * X8)


# ---------------------------------------------------------------- BUG-1

ENERGY = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
en = lin(2, 1) >> sum
En(x, y) = en([x, y])
dE(x, y) = '[y] En(x, y)
D = data(X, Y)
fit = @ E[(x, y) ~ D] (dE(x, 0.3) - y)^2
fit via lbfgs
"""


def test_module_params_under_gradient_binder_are_discovered():
    # the linear energy En = w1 x + w2 y + b has dE/dy = w2, so the loss
    # E[(w2 - y)^2] has the closed-form optimum w2 = mean(Y)
    p = Program(ENERGY, data={"X": X8, "Y": Y8})
    w = p.run("fit")
    w2 = np.asarray(w["lin0.W"])[0, 1]
    np.testing.assert_allclose(w2, np.mean(Y8), atol=1e-8)
    np.testing.assert_allclose(w.objective, np.var(Y8), atol=1e-8)


def test_gradient_binder_matches_touch_workaround():
    # the report's workaround (+ 0 En(x, y)) must agree with the plain form
    src2 = ENERGY.replace("(dE(x, 0.3) - y)^2", "(dE(x, 0.3) - y)^2 + 0 En(x, y)")
    a = Program(ENERGY, data={"X": X8, "Y": Y8}).run("fit")
    b = Program(src2, data={"X": X8, "Y": Y8}).run("fit")
    np.testing.assert_allclose(a.objective, b.objective, atol=1e-8)


# ---------------------------------------------------------------- BUG-2

def test_inner_selection_nothing_to_choose_error_explains_itself():
    p = Program("""
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
en = lin(2, 1) >> sum
En(x, y) = en([x, y])
pred(x) = @[y: R] En(x, y)
D = data(X, Y)
fit = @ E[(x, y) ~ D] (pred(x) - y)^2
""", data={"X": X8, "Y": Y8})
    with pytest.raises(SelError, match=r"nothing to choose.*inner selection.*not supported"):
        p.run("fit")


# ---------------------------------------------------------------- BUG-3

def test_where_after_expectation_sees_the_draws_exactly():
    # U(1.0, 1.0) is a point mass, so the expectation is exact: z = a x + x = 2x
    p = Program("""
m = E[x ~ D, a ~ U(1.0, 1.0)] (z - x)^2
  where z = a x + x
D = data(X)
""", data={"X": X8})
    np.testing.assert_allclose(np.asarray(p.eval("m")), np.mean(X8 ** 2), atol=1e-12)


def test_where_after_expectation_monte_carlo():
    # E[(a^2 x - x)^2] = mean(x^2) * E[(a^2-1)^2] = mean(x^2) * 8/15 over a ~ U(0,1)
    p = Program("""
mf = E[x ~ D, a ~ U(0.0, 1.0)] (a z - x)^2
  where z = a x
D = data(X)
""", data={"X": X8}, samples=4096)
    got = float(np.asarray(p.eval("mf")))
    ref = np.mean(X8 ** 2) * 8.0 / 15.0
    np.testing.assert_allclose(got, ref, rtol=0.1)


def test_where_def_not_using_draws_still_feeds_the_draw_line():
    p = Program("""
m2 = E[x ~ D2] x^2
  where D2 = data(X)
""", data={"X": X8})
    np.testing.assert_allclose(np.asarray(p.eval("m2")), np.mean(X8 ** 2), atol=1e-12)


def test_guide_ppo_ratio_pattern():
    # the guide's ppo pattern: r = pi(s)[a] / pold(s)[a] under the E's draws
    S = np.array([0.3, -0.5, 1.1, 0.0])
    A = np.array([0, 2, 1, 1])
    p = Program("""
pi(s)   = softmax([s, -s, 0.5 s])
pold(s) = softmax([0.9 s, -s, 0.4 s])
obj = E[(s, a) ~ buf] min(r, clip(r, 0.8, 1.2))
  where r = pi(s)[a] / pold(s)[a]
buf = data(S, A)
""", data={"S": S, "A": A})

    def smax(v):
        e = np.exp(v - np.max(v))
        return e / e.sum()

    ref = np.mean([min(r, np.clip(r, 0.8, 1.2))
                   for s, a in zip(S, A)
                   for r in [smax(np.array([s, -s, 0.5 * s]))[a]
                             / smax(np.array([0.9 * s, -s, 0.4 * s]))[a]]])
    np.testing.assert_allclose(np.asarray(p.eval("obj")), ref, atol=1e-10)


# ---------------------------------------------------------------- BUG-4

def test_recurrence_alias_in_where_gets_a_clear_error():
    p = Program("""
g(y) = 2 y
pred(x) = ys[5]
  where ys[s: 0..5] = ys[s-1] - 0.1 g(y),  ys[0] = x,  y = ys[s-1]
""")
    with pytest.raises(SelError, match=r"'y' uses 's', the step index of 'ys'"):
        p.eval("pred(1.0)")


# ---------------------------------------------------------------- BUG-5

ITER_SRC = """
th[k] = @[P: [2]] E[e ~ N] ||P - th[k-1] - 1.0 + 0.1 e||^2
th[0] = zeros(2)
D = data(X)
th via adam(0.2, 10) iterations 3{SAMPLES}
"""


def test_samples_on_the_via_line_of_an_iterated_selection():
    # samples S on the strategy line must give the same trajectory as
    # Program(..., samples=S)
    a = Program(ITER_SRC.format(SAMPLES=" samples 3"), data={"X": X8}, samples=64)
    b = Program(ITER_SRC.format(SAMPLES=""), data={"X": X8}, samples=3)
    np.testing.assert_allclose(np.asarray(a.eval("th")), np.asarray(b.eval("th")), atol=1e-12)
    c = Program(ITER_SRC.format(SAMPLES=""), data={"X": X8}, samples=64)
    assert not np.allclose(np.asarray(a.eval("th")), np.asarray(c.eval("th")))


# ---------------------------------------------------------------- BUG-6

def test_constraint_surfaces_the_recurrence_length_error():
    p = Program("""
hb(al, be, l) = e[T]
  where e[t] = (1 + be - al l) e[t-1] - be e[t-2],  e[0] = 1,  e[1] = 1 - al l
T = 10
ball = @[d: [2], s] s  st  hb(d[0], d[1], lam[j]) <= s
""", data={"lam": np.array([0.5, 1.0, 2.0])})
    with pytest.raises(SelError, match=r"cannot tell how long 'e' is"):
        p.run("ball")


# ---------------------------------------------------------------- BUG-7

def test_fn_does_not_resolve_per_call():
    p = Program("""
th[k: 0..10] = @[P: [2]] (P . P - th[k-1][0] - 1)^2 + ||P - th[k-1]||^2
th[0] = zeros(2)
th via newton
pred(x) = th[10] . [x, x]
""")
    f = p.fn("pred")
    v1 = float(np.asarray(f(1.0)))
    reads = p.ev.slot_reads
    v2 = float(np.asarray(f(1.0)))
    assert v1 == v2
    # a cached iterate reads no slots, so the loop cannot be re-solving
    assert p.ev.slot_reads == reads


# ---------------------------------------------------------------- sg(x)

def test_sg_stops_the_gradient():
    p = Program("""
g1(w) = '[w] sg(w) w
g2(w) = '[w] w w
""")
    np.testing.assert_allclose(np.asarray(p.eval("g1(3.0)")), 3.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("g2(3.0)")), 6.0, atol=1e-12)


def test_sg_target_in_a_selection():
    # v minimises (v - 2)^2; w regresses onto the detached target sg(v + 1)
    p = Program("fit = @[w: R, v: R] (w - sg(v + 1))^2 + (v - 2)^2")
    w = p.run("fit")
    np.testing.assert_allclose(np.asarray(w["v"]), 2.0, atol=1e-8)
    np.testing.assert_allclose(np.asarray(w["w"]), 3.0, atol=1e-8)


def test_sg_meanflow_style_module_target():
    # a module trained to match a detached transform of its own output: the
    # fixed points are f(x) = 0 pointwise on the data (f = sg(f) - f has
    # gradient -1 toward f = 0 ... here: minimise (f - sg(f/2))^2, fixed
    # point f = 0, reachable only if gradients flow around sg)
    p = Program("""
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
f = lin(1, 4) >> tanh >> lin(4, 1) >> sum
D = data(X)
fit = @ E[x ~ D] (f([x]) - sg(0.5 f([x])))^2 + 0.01 (f([0.3]) - 1)^2
fit via adam(0.05, 400)
""", data={"X": X8})
    w = p.run("fit")
    assert np.isfinite(w.objective)


# ---------------------------------------------------------------- explicit ranges

def test_scalar_recurrence_with_explicit_range_matches_numpy():
    # the report's heavy-ball residual, with no dummy tensor
    p = Program("""
hb(al, be, l) = e[T]
  where e[t: 0..T] = (1 + be - al l) e[t-1] - be e[t-2],  e[0] = 1,  e[1] = 1 - al l
T = 10
""")
    got = float(np.asarray(p.eval("hb(0.1, 0.5, 2.0)")))
    e = [1.0, 1.0 - 0.1 * 2.0]
    for _ in range(2, 11):
        e.append((1 + 0.5 - 0.1 * 2.0) * e[-1] - 0.5 * e[-2])
    np.testing.assert_allclose(got, e[10], rtol=1e-12)


def test_coupled_recurrences_with_explicit_ranges_match_numpy():
    # Muon-shaped momentum pair over scalars, no tick tensor
    p = Program("""
W[k: 0..9] = W[k-1] - 0.1 m[k-1]
m[k: 0..9] = 0.9 m[k-1] + 2 W[k-1]
W[0] = 1.0
m[0] = 0.0
""")
    W, m = [1.0], [0.0]
    for k in range(1, 10):
        W.append(W[k - 1] - 0.1 * m[k - 1])
        m.append(0.9 * m[k - 1] + 2 * W[k - 1])
    np.testing.assert_allclose(np.asarray(p.eval("W")), W, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("m")), m, rtol=1e-12)


def test_pointwise_definition_with_explicit_range():
    p = Program("y[i: 0..4] = i^2")
    np.testing.assert_allclose(np.asarray(p.eval("y")), [0, 1, 4, 9, 16])


def test_iterated_selection_takes_its_length_from_the_range():
    p = Program("""
th[k: 0..3] = @[P: [2]] (P[0] - th[k-1][0] - 1)^2 + (P[1] - 2)^2
th[0] = zeros(2)
th via newton
""")
    th = np.asarray(p.eval("th"))
    np.testing.assert_allclose(th[:, 0], [0, 1, 2, 3], atol=1e-6)


def test_explicit_range_too_long_for_a_schedule_is_an_error():
    p = Program("""
s[t: 0..8] = s[t-1] + y[t]
s[0] = 0
""", data={"y": np.ones(5)})
    with pytest.raises(SelError, match=r"runs past the end"):
        p.eval("s")


def test_explicit_range_round_trips_through_the_printer():
    src = "e[t: 0..T] = e[t-1] + 1"
    assert parse(to_ascii(parse(src))) == parse(src)


# ---------------------------------------------------------------- explicit start

def test_strategy_start_escapes_the_symmetric_saddle():
    p = Program("well = @[a: R] (a^2 - 1)^2\nwell via newton start a: 0.9")
    np.testing.assert_allclose(np.asarray(p.run("well")["a"]), 1.0, atol=1e-6)


def test_run_start_overrides_the_default():
    p = Program("well = @[a: R] (a^2 - 1)^2\nwell via newton")
    np.testing.assert_allclose(np.asarray(p.run("well", start={"a": -0.7})["a"]),
                               -1.0, atol=1e-6)


def test_start_values_are_really_the_starting_point():
    # a zero-step solver returns its start untouched
    p = Program("f = @[a: [2]] ||a||^2\nf via sgd(0.0, 1) start a: [5.0, 6.0]")
    np.testing.assert_allclose(np.asarray(p.run("f")["a"]), [5.0, 6.0], atol=1e-12)


def test_start_errors_name_the_choices():
    p = Program("f = @[a: R, b: R] (a - 1)^2 + (b - 2)^2\nf via newton start 0.5")
    with pytest.raises(SelError, match=r"several variables.*start"):
        p.run("f")
    p2 = Program("well = @[a: R] (a^2 - 1)^2")
    with pytest.raises(SelError, match=r"no variable 'z'"):
        p2.run("well", start={"z": 1.0})


# ---------------------------------------------------------------- new builtins

def test_topk_sort_concat_against_numpy():
    p = Program("""
v = [3.0, 1.0, 4.0, 1.0, 5.0]
m = topk(v, 2)
s = sort(v)
c = concat(v, [9.0, 8.0])
cs = concat(2.0, v)
""")
    np.testing.assert_allclose(np.asarray(p.eval("m")), [0, 0, 1, 0, 1])
    np.testing.assert_allclose(np.asarray(p.eval("s")), np.sort([3, 1, 4, 1, 5]))
    np.testing.assert_allclose(np.asarray(p.eval("c")), [3, 1, 4, 1, 5, 9, 8])
    np.testing.assert_allclose(np.asarray(p.eval("cs")), [2, 3, 1, 4, 1, 5])


def test_topk_mask_inside_attention():
    p = Program("att(s) = softmax(s + log(topk(s, 2)))")
    s = np.array([1.0, 0.1, 2.0, 0.2])
    got = np.asarray(p.fn("att")(s))
    e = np.exp(np.array([1.0, 2.0]) - 2.0)
    ref = np.zeros(4)
    ref[[0, 2]] = e / e.sum()
    np.testing.assert_allclose(got, ref, atol=1e-10)


def test_transpose_is_a_prelude_definition():
    from sel.builtins import make_builtins
    assert "transpose" not in make_builtins().vars
    p = Program("A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\nAt = transpose(A)")
    np.testing.assert_allclose(np.asarray(p.eval("At")),
                               np.array([[1.0, 2, 3], [4, 5, 6]]).T)


def test_gradients_flow_through_transpose():
    p = Program("loss = @[M: [2, 2]] ||transpose(M) - T||^2\nloss via newton",
                data={"T": np.array([[1.0, 2.0], [3.0, 4.0]])})
    np.testing.assert_allclose(np.asarray(p.run("loss")["M"]),
                               [[1.0, 3.0], [2.0, 4.0]], atol=1e-8)


# ---------------------------------------------------------------- compiled path

def test_new_surface_compiles_and_matches_the_interpreter(tmp_path):
    import importlib.util
    from sel.compiler import compile_source

    src = """
hb = e[T]
  where e[t: 0..T] = 1.5 e[t-1] - 0.5 e[t-2],  e[0] = 1,  e[1] = 0.8
T = 10
g(w) = '[w] sg(w) w
out = g(3.0) + hb
mask = topk([3.0, 1.0, 4.0, 1.0, 5.0], 2)
tr = transpose([[1.0, 2.0], [3.0, 4.0]])
"""
    p = Program(src)
    path = tmp_path / "report4_c.py"
    path.write_text(compile_source(src, {}))
    spec = importlib.util.spec_from_file_location("report4_c", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ns = m.program()
    for name in ("out", "mask", "tr"):
        v = getattr(ns, name)
        v = v() if callable(v) else v
        np.testing.assert_allclose(np.asarray(v), np.asarray(p.eval(name)), atol=1e-12)


# ---------------------------------------------------------------- minimax hint

def test_direct_minimax_witness_suggests_the_epigraph_form():
    p = Program("""
F = [[1.0, 0.2], [0.3, 0.9], [0.5, 0.5]]
ball = @[a: [2]] ^[j] (F[j] . a - 0.1)^2
ball via nelder
""")
    assert "epigraph" in p.run("ball").note
