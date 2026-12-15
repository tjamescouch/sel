"""Step rules: `fit via rule(step) steps N` makes the optimizer part of the
program. The rule is a SEL function (x, g, state...) -> (x', state'...),
applied to every decision tensor separately; the runtime keeps the gradient,
minibatching, fresh noise per step, the augmented Lagrangian, the witness and
the compile path. Differential tests: a rule written with sgd's equations must
reproduce `via sgd` bit for bit, and hand-rolled rules must match numpy."""
import importlib.util

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402

rng = np.random.default_rng(0)
X32 = rng.normal(size=(32, 3))
Y32 = X32 @ np.array([1.0, -2.0, 0.5]) + 0.1 * rng.normal(size=32)
DATA = {"X": X32, "y": Y32}

LSQ = """
D = data(X, y)
fit = @[w: [3]] E[(x, t) ~ D] (x . w - t)^2
"""


def test_rule_with_sgd_equations_matches_sgd_exactly():
    # same equations, same seed, same minibatch keys: identical trajectories
    a = Program(LSQ + """
step(w, g, m) = (w - 0.05 (0.9 m + g), 0.9 m + g)
fit via rule(step) steps 60 batch 8
""", data=DATA)
    b = Program(LSQ + "fit via sgd(0.05, 60) batch 8", data=DATA)
    wa, wb = a.run("fit"), b.run("fit")
    np.testing.assert_array_equal(np.asarray(wa["w"]), np.asarray(wb["w"]))
    assert wa.method == "rule(step)"
    assert wa.converged is None          # a step budget, like the other stochastic solvers


def test_momentum_rule_matches_numpy():
    p = Program(LSQ + """
step(w, g, m) = (w - 0.05 (0.9 m + g), 0.9 m + g)
fit via rule(step) steps 25
""", data=DATA)
    w = np.asarray(p.run("fit")["w"])
    ref, m = np.zeros(3), np.zeros(3)
    for _ in range(25):
        g = 2.0 * X32.T @ (X32 @ ref - Y32) / len(Y32)
        m = 0.9 * m + g
        ref = ref - 0.05 * m
    np.testing.assert_allclose(w, ref, atol=1e-12)


def test_sign_rule_on_a_matrix_matches_numpy():
    # a Muon-shaped rule: the update is a nonlinear function of the momentum,
    # applied to the weight MATRIX (not the flat vector)
    T = np.array([[1.0, -2.0], [0.5, 3.0]])
    p = Program("""
step(W, g, m) = (W - 0.02 sign(0.9 m + g), 0.9 m + g)
fit = @[W: [2, 2]] ||W - T||^2
fit via rule(step) steps 30
""", data={"T": T})
    W = np.asarray(p.run("fit")["W"])
    ref, m = np.zeros((2, 2)), np.zeros((2, 2))
    for _ in range(30):
        g = 2.0 * (ref - T)
        m = 0.9 * m + g
        ref = ref - 0.02 * np.sign(m)
    np.testing.assert_allclose(W, ref, atol=1e-12)


def test_stateless_rule_is_plain_gradient_descent():
    p = Program(LSQ + "step(w, g) = w - 0.1 g\nfit via rule(step) steps 40", data=DATA)
    w = np.asarray(p.run("fit")["w"])
    ref = np.zeros(3)
    for _ in range(40):
        ref = ref - 0.1 * 2.0 * X32.T @ (X32 @ ref - Y32) / len(Y32)
    np.testing.assert_allclose(w, ref, atol=1e-12)


def test_rule_applies_per_decision_tensor():
    # normalised gradient descent: the norm is per tensor, so a joint flat
    # update would give a different trajectory
    ca, CB = np.array([3.0, -1.0]), np.array([[2.0, 0.0], [0.0, -4.0]])
    p = Program("""
step(x, g) = x - 0.5 g / (||g|| + 1.0)
fit = @[a: [2], B: [2, 2]] ||a - ca||^2 + ||B - CB||^2
fit via rule(step) steps 20
""", data={"ca": ca, "CB": CB})
    w = p.run("fit")
    ra, rB = np.zeros(2), np.zeros((2, 2))
    for _ in range(20):
        ga, gB = 2.0 * (ra - ca), 2.0 * (rB - CB)
        ra = ra - 0.5 * ga / (np.linalg.norm(ga) + 1.0)
        rB = rB - 0.5 * gB / (np.linalg.norm(gB) + 1.0)
    np.testing.assert_allclose(np.asarray(w["a"]), ra, atol=1e-12)
    np.testing.assert_allclose(np.asarray(w["B"]), rB, atol=1e-12)


def test_rule_under_an_equality_constraint():
    # the augmented Lagrangian keeps working around a rule inner solver
    p = Program("""
step(w, g, m) = (w - 0.02 (0.9 m + g), 0.9 m + g)
fit = @[w: [2]] ||w - c||^2  st  w[0] + w[1] = 1
fit via rule(step) steps 600
""", data={"c": np.array([2.0, 0.0])})
    w = p.run("fit")
    np.testing.assert_allclose(np.asarray(w["w"]), [1.5, -0.5], atol=1e-3)
    assert w.violation < 1e-3


def test_iterated_selection_via_rule_matches_sgd():
    common = """
th[k: 0..3] = @[P: [2]] E[e ~ N] ||P - th[k-1] - 1.0 + 0.1 e||^2
th[0] = zeros(2)
"""
    a = Program(common + """
step(x, g, m) = (x - 0.1 (0.9 m + g), 0.9 m + g)
th via rule(step) steps 40 samples 4
""")
    b = Program(common + "th via sgd(0.1, 40) samples 4")
    np.testing.assert_array_equal(np.asarray(a.eval("th")), np.asarray(b.eval("th")))


def test_compiled_rule_matches_interpreter(tmp_path):
    from sel.compiler import compile_source
    src = """
D = data(X, y)
step(w, g, m) = (w - 0.05 (0.9 m + g), 0.9 m + g)
fit = @[w: [3]] E[(x, t) ~ D] (x . w - t)^2
fit via rule(step) steps 80 batch 8

th[k: 0..3] = @[P: [2]] (P[0] - th[k-1][0] - 1)^2 + (P[1] - 2)^2
th[0] = zeros(2)
th via rule(step) steps 60
"""
    p = Program(src, data=DATA)
    w = p.run("fit")
    th_i = np.asarray(p.eval("th"))
    path = tmp_path / "rule_c.py"
    path.write_text(compile_source(src, DATA))
    spec = importlib.util.spec_from_file_location("rule_c", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ns = m.program(X=X32, y=Y32)
    wc, info = ns.fit_solve()
    np.testing.assert_allclose(np.asarray(wc["w"]), np.asarray(w["w"]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(ns.th()), th_i, atol=1e-9)


def test_muon_as_a_step_rule_matches_numpy():
    # the report's flagship gap: Muon -- Newton-Schulz orthogonalisation of
    # the momentum, written in SEL with an explicit-range recurrence -- handed
    # to `fit` as a strategy instead of hand-rolled as a weight recurrence
    rng2 = np.random.default_rng(1)
    Xd = rng2.normal(size=(64, 4))
    Yd = Xd @ rng2.normal(size=(4, 3))
    p = Program("""
D = data(X, Y)
ns(G) = Z[5]
  where Z[i: 0..5] = 3.4445 Z[i-1] - 4.7750 ((Z[i-1] transpose(Z[i-1])) Z[i-1])
                     + 2.0315 ((Z[i-1] transpose(Z[i-1])) ((Z[i-1] transpose(Z[i-1])) Z[i-1])),
        Z[0] = G / (||G|| + 1e-12)
muon(W, g, m) = (W - 0.05 ns(0.9 m + g), 0.9 m + g)
fit = @[W: [4, 3]] E[(x, y) ~ D] ||transpose(W) x - y||^2
fit via rule(muon) steps 60
""", data={"X": Xd, "Y": Yd})
    W = np.asarray(p.run("fit")["W"])

    def ns(G):
        Z = G / (np.linalg.norm(G) + 1e-12)
        for _ in range(5):
            A = Z @ Z.T
            Z = 3.4445 * Z - 4.7750 * (A @ Z) + 2.0315 * (A @ (A @ Z))
        return Z

    ref, m = np.zeros((4, 3)), np.zeros((4, 3))
    for _ in range(60):
        g = 2.0 * Xd.T @ (Xd @ ref - Yd) / len(Xd)
        m = 0.9 * m + g
        ref = ref - 0.05 * ns(m)
    np.testing.assert_allclose(W, ref, atol=1e-12)


# ---------------------------------------------------------------- errors

def test_rule_needs_a_function():
    p = Program("fit = @[w: R] (w - 1)^2\nfit via rule(3) steps 10")
    with pytest.raises(SelError, match=r"rule\(step\) takes a SEL function"):
        p.run("fit")


def test_rule_needs_x_and_g():
    p = Program("step(x) = x\nfit = @[w: R] (w - 1)^2\nfit via rule(step) steps 10")
    with pytest.raises(SelError, match=r"at least \(x, g\)"):
        p.run("fit")


def test_rule_return_count_is_checked():
    p = Program("""
step(x, g, m) = x - 0.1 g
fit = @[w: R] (w - 1)^2
fit via rule(step) steps 10
""")
    with pytest.raises(SelError, match=r"must return 2 value"):
        p.run("fit")


def test_rule_return_shape_is_checked():
    p = Program("""
step(x, g) = sum(x) - 0.1 sum(g)
fit = @[w: [2]] ||w - c||^2
fit via rule(step) steps 10
""", data={"c": np.array([1.0, 2.0])})
    with pytest.raises(SelError, match=r"shape"):
        p.run("fit")


def test_steps_option_belongs_to_rule():
    p = Program("fit = @[w: R] (w - 1)^2\nfit via adam(0.1) steps 50")
    with pytest.raises(SelError, match=r"'steps' sets the step count of a step rule"):
        p.run("fit")


def test_warmup_rejected_with_rule():
    p = Program("""
step(x, g) = x - 0.1 g
fit = @[w: R] (w - 1)^2
fit via rule(step) steps 10 warmup 5
""")
    with pytest.raises(SelError, match=r"writes its own schedule"):
        p.run("fit")
