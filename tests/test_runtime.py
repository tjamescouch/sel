"""End-to-end tests: programs run, and answers match independent references."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402


def rng(seed):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- classical

def test_least_squares_matches_lstsq():
    r = rng(0)
    X = r.normal(size=(50, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.01 * r.normal(size=50)
    w = Program("fit = @ ||y - X ?w||^2", data={"X": X, "y": y}).run("fit")
    assert w.converged
    np.testing.assert_allclose(w["w"], np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)


def test_ridge_closed_form_and_nested_tuning():
    r = rng(1)
    d = 8
    X, Xv = r.normal(size=(40, d)), r.normal(size=(30, d))
    wt = r.normal(size=d)
    y, yv = X @ wt + 0.5 * r.normal(size=40), Xv @ wt + 0.5 * r.normal(size=30)
    p = Program("""
R(l) = @ ||y - X ?w||^2 + l ||w||^2
tune = @[l >= 0] ||yv - Xv R(l)||^2
""", data=dict(X=X, y=y, Xv=Xv, yv=yv))

    ridge = lambda l: np.linalg.solve(X.T @ X + l * np.eye(d), X.T @ y)
    np.testing.assert_allclose(p.eval("R(3)"), ridge(3.0), atol=1e-10)

    w = p.run("tune")
    val = lambda l: np.sum((yv - Xv @ ridge(l)) ** 2)
    grid = np.logspace(-6, 3, 2000)
    assert w.objective <= min(val(l) for l in grid) + 1e-6
    assert w["l"] >= -1e-8                  # a boundary optimum, to within the constraint tolerance


def test_svm_separates_data_and_flags_nonsmoothness():
    r = rng(2)
    X = np.vstack([r.normal(size=(30, 2)) + 2.5, r.normal(size=(30, 2)) - 2.5])
    y = np.r_[np.ones(30), -np.ones(30)]
    w = Program("svm = @ ||?w||^2 / 2 + C +[i] relu(1 - y[i] (w . x[i] + ?b))",
                data=dict(x=X, y=y, C=1.0)).run("svm")
    assert np.all(np.sign(X @ w["w"] + w["b"]) == y)
    assert "not smooth" in w.note


def test_kmeans_multistart_recovers_centres_and_reports_disagreement():
    r = rng(3)
    centres = np.array([[0, 0], [4, 0], [0, 4.0]])
    X = np.vstack([c + 0.3 * r.normal(size=(30, 2)) for c in centres])
    w = Program("""
km = @[mu: [k, d]] +[i] _[c] ||x[i] - mu[c]||^2
km via lbfgs seeds 0..9
""", data=dict(x=X, k=3, d=2)).run("km")
    found = w["mu"][np.lexsort(w["mu"].T[::-1])]
    expect = centres[np.lexsort(centres.T[::-1])]
    np.testing.assert_allclose(found, expect, atol=0.2)
    assert len(w.starts) == 10 and min(w.starts) == pytest.approx(w.objective)


# ---------------------------------------------------------------- equations

def test_damped_oscillator_matches_exact_solution():
    c, k = 0.3, 4.0
    w = Program("""
osc = @[u: R -> R] int[t: 0..10] (u''(t) + c u'(t) + k u(t))^2  st  u(0) = 1, u'(0) = 0
osc via lsq disc u: cheb(32)
""", data=dict(c=c, k=k)).run("osc")
    om = np.sqrt(k - c ** 2 / 4)
    t = np.linspace(0, 10, 21)
    exact = np.exp(-c * t / 2) * (np.cos(om * t) + c / (2 * om) * np.sin(om * t))
    np.testing.assert_allclose(w["u"](t), exact, atol=1e-9)
    assert w.violation < 1e-9


# ---------------------------------------------------------------- neural networks

MLP = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
mlp(n, h, m) = lin(n, h) >> tanh >> lin(h, m)
net = mlp(2, 16, 2)
D   = data(X, Y)
clf = @ E[(x, y) ~ D] xent(net x, y)
pred[i] = net X[i]
"""


def test_mlp_learns_two_moons_and_predictions_use_trained_weights():
    r = rng(4)
    a = r.uniform(0, np.pi, 100)
    X = np.vstack([np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)]])
    X = X + 0.08 * r.normal(size=X.shape)
    Y = np.r_[np.zeros(100, int), np.ones(100, int)]
    p = Program(MLP, data=dict(X=X, Y=Y))
    before = np.mean(p.eval("pred").argmax(1) == Y)
    w = p.run("clf")
    after = np.mean(p.eval("pred").argmax(1) == Y)
    assert after >= 0.99 and after > before
    assert w.method.startswith("lbfgs")


def test_attention_matches_softmax_reference():
    r = rng(5)
    Q, K, V = r.normal(size=(5, 4)), r.normal(size=(7, 4)), r.normal(size=(7, 3))
    p = Program("""
attn(Q, K, V)[i] = E[j ~ %[j; sqrt(d)] -Q[i] . K[j]] V[j]
A = attn(Qd, Kd, Vd)
""", data=dict(d=4.0, Qd=Q, Kd=K, Vd=V))
    S = Q @ K.T / 2.0
    Wt = np.exp(S - S.max(1, keepdims=True))
    Wt /= Wt.sum(1, keepdims=True)
    np.testing.assert_allclose(p.eval("A"), Wt @ V, atol=1e-12)


def test_einstein_summation_in_pointwise_definitions():
    r = rng(6)
    W, x, b = r.normal(size=(3, 4)), r.normal(size=4), r.normal(size=3)
    p = Program("y[i] = W[i, j] x[j] + b[i]", data=dict(W=W, x=x, b=b))
    np.testing.assert_allclose(p.eval("y"), W @ x + b, atol=1e-12)


def test_gradient_binder():
    x = np.array([1.0, 2.0, 3.0])
    p = Program("g = '[w] ||w||^2 / 2", data=dict(w=x))
    np.testing.assert_allclose(p.eval("g"), x)


def test_strategy_override_from_python():
    r = rng(7)
    X = r.normal(size=(30, 2))
    y = X @ np.array([0.5, 1.5])
    p = Program("fit = @ ||y - X ?w||^2", data=dict(X=X, y=y))
    w = p.run("fit", via="adam(0.05, 3000)")
    assert w.method == "adam(0.05, 3000)"
    np.testing.assert_allclose(w["w"], [0.5, 1.5], atol=1e-3)


# ---------------------------------------------------------------- errors

def test_shape_that_cannot_be_inferred_is_reported():
    with pytest.raises(SelError, match="cannot infer the shape of w"):
        Program("bad = @ ||?w||^2").run("bad")


def test_unknown_name():
    with pytest.raises(SelError, match="unknown name 'Z'"):
        Program("f = Z + 1").eval("f")


def test_constrained_inner_selection_needs_derivative_free_strategy():
    p = Program("""
R(l) = @[w >= 0] ||y - w||^2 + l ||w||^2
tune = @[l >= 0] ||y - R(l)||^2
tune via lbfgs
""", data=dict(y=np.ones(3)))
    with pytest.raises(SelError, match="inner selection with inequality constraints"):
        p.run("tune")


# ---------------------------------------------------------------- recurrences and constraints

def test_rnn_recurrence_matches_loop():
    r = rng(10)
    H, T = 4, 6
    Wh, Wx, xs = 0.5 * r.normal(size=(H, H)), r.normal(size=(H, 3)), r.normal(size=(T, 3))
    p = Program("""
rnn = \\xs. s
  where s[t] = tanh(Wh s[t-1] + Wx xs[t]),  s[0] = zeros(H)
S = rnn X
""", data=dict(Wh=Wh, Wx=Wx, X=xs, H=H))
    ref = [np.zeros(H)]
    for t in range(1, T):
        ref.append(np.tanh(Wh @ ref[-1] + Wx @ xs[t]))
    np.testing.assert_allclose(p.eval("S"), np.array(ref), atol=1e-12)


def _mpc_reference(A, B, x0, T, r):
    n, m = B.shape
    M, c = np.zeros((T * n, T * m)), np.zeros(T * n)
    for t in range(T):
        c[t * n:(t + 1) * n] = np.linalg.matrix_power(A, t + 1) @ x0
        for j in range(t + 1):
            M[t * n:(t + 1) * n, j * m:(j + 1) * m] = np.linalg.matrix_power(A, t - j) @ B
    big = np.vstack([M, np.sqrt(r) * np.eye(T * m)])
    return np.linalg.lstsq(big, np.r_[-c, np.zeros(T * m)], rcond=None)[0]


def test_mpc_as_recurrence_and_as_for_all_constraints_agree_with_reference():
    A, B = np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.0], [0.1]])
    data = dict(A=A, B=B, x0=np.array([1.0, 0.0]), T=20, r=0.1)
    ref = _mpc_reference(A, B, data["x0"], 20, 0.1)
    rec = Program("""
mpc = @[u: [T, 1]] +[t] (||x[t+1]||^2 + r ||u[t]||^2)
  where x[t] = A x[t-1] + B u[t-1], x[0] = x0
""", data=data).run("mpc")
    con = Program("""
mpc = @[u: [T, 1], x: [T+1, 2]] +[t] (||x[t+1]||^2 + r ||u[t]||^2)
        st  x[t+1] = A x[t] + B u[t],  x[0] = x0
""", data=data).run("mpc")
    np.testing.assert_allclose(rec["u"].ravel(), ref, atol=1e-10)
    np.testing.assert_allclose(con["u"].ravel(), ref, atol=1e-6)
    assert con.violation < 1e-8


def test_unequal_index_ranges_without_offsets_are_an_error():
    p = Program("v = +[i] a[i] b[i]", data=dict(a=np.ones(3), b=np.ones(4)))
    with pytest.raises(SelError, match="ranges over 3 in one place and 4"):
        p.eval("v")


def test_row_constraints_project_onto_simplices():
    M = rng(11).normal(size=(4, 3))
    w = Program("P = @[Q >= 0] ||Q - M||^2  st  +[j] Q[i, j] = 1", data=dict(M=M)).run("P")

    def project(v):                       # Euclidean projection onto the simplex
        u = np.sort(v)[::-1]
        css = np.cumsum(u)
        k = np.nonzero(u * np.arange(1, len(v) + 1) > css - 1)[0][-1]
        return np.maximum(v - (css[k] - 1) / (k + 1), 0)

    np.testing.assert_allclose(w["Q"], np.array([project(m) for m in M]), atol=1e-5)


# ---------------------------------------------------------------- distributions

def test_gaussian_maximum_likelihood_through_log_density():
    X = rng(12).normal(size=(500, 2)) * [0.5, 2.0] + [1.0, -3.0]
    w = Program("""
D  = data(X)
ml = @[mu: [2], ls: [2]] -E[x ~ D] log N(mu, exp(ls)) x
""", data=dict(X=X)).run("ml")
    np.testing.assert_allclose(w["mu"], X.mean(0), atol=1e-8)
    np.testing.assert_allclose(np.exp(w["ls"]), X.std(0), atol=1e-8)


def test_reparameterised_gradients_through_samples():
    target = np.array([1.0, 2.0, 3.0])
    w = Program("fit = @[mu: [3]] E[z ~ N(mu, 1)] ||z - target||^2",
                data=dict(target=target), samples=4000).run("fit")
    np.testing.assert_allclose(w["mu"], target, atol=0.1)


def test_noise_shape_is_inferred_and_monte_carlo_converges():
    A = rng(13).normal(size=(3, 4))
    v = Program("v = E[z ~ N] ||A z||^2", data=dict(A=A), samples=40000).eval("v")
    assert abs(v - np.sum(A * A)) < 0.05 * np.sum(A * A)


def test_integer_uniform_is_exact_and_kl_is_closed_form():
    assert Program("v = E[t ~ U(1, 4)] t^2").eval("v") == pytest.approx(7.5)
    kl = Program("v = KL(N(m, s), N)", data=dict(m=np.array([1.0]), s=np.array([2.0]))).eval("v")
    assert kl == pytest.approx(np.log(0.5) + 2.5 - 0.5)


# ---------------------------------------------------------------- gradients through selections

def test_tuning_by_implicit_differentiation_agrees_with_grid():
    r = rng(1)
    d = 8
    X = r.normal(size=(40, d))
    wt = r.normal(size=d)
    y = X @ wt + 0.5 * r.normal(size=40)
    Xv = r.normal(size=(30, d))
    yv = Xv @ wt + 0.5 * r.normal(size=30)
    p = Program("R(l) = @ ||y - X ?w||^2 + l ||w||^2\ntune = @[l >= 0] ||yv - Xv R(l)||^2",
                data=dict(X=X, y=y, Xv=Xv, yv=yv))
    by_gradient, by_grid = p.run("tune"), p.run("tune", via="grid")
    assert by_gradient.method.startswith("newton")
    assert by_gradient.objective == pytest.approx(by_grid.objective, rel=1e-9)
    assert by_gradient["l"] == pytest.approx(by_grid["l"], rel=1e-5)


def test_implicit_maml_matches_closed_form():
    r = rng(0)
    nT, m, d, a = 12, 6, 3, 0.25
    base = r.normal(size=d)
    Xs = r.normal(size=(nT, m, d))
    Ys = np.stack([Xs[k] @ (base + 0.3 * r.normal(size=d)) + 0.05 * r.normal(size=m) for k in range(nT)])
    w = Program("""
L(T, p)      = ||ty - tX p||^2  where tX = fst(T), ty = snd(T)
adapt(th, T) = @ L(T, ?p) + ||p - th||^2 / (2 a)
tasks        = data(Xs, Ys)
meta         = @ E[T ~ tasks] L(T, adapt(?th, T))
""", data=dict(Xs=Xs, Ys=Ys, a=a, fst=lambda T: T[0], snd=lambda T: T[1])).run("meta")
    rows, rhs = [], []
    for X_, y_ in zip(Xs, Ys):
        Ainv = np.linalg.inv(2 * X_.T @ X_ + np.eye(d) / a)
        rows.append(X_ @ (Ainv / a))
        rhs.append(y_ - X_ @ (Ainv @ (2 * X_.T @ y_)))
    th = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
    np.testing.assert_allclose(w["th"], th, atol=1e-10)


# ---------------------------------------------------------------- games

def test_min_max_game_reaches_analytic_saddle_point():
    r = rng(0)
    B, c, d = r.normal(size=(3, 2)), r.normal(size=3), r.normal(size=2)
    w = Program("game = @[x: [3]] ^[y: [2]] ||x||^2 / 2 + x . (B y) - ||y||^2 / 2 + c . x - d . y",
                data=dict(B=B, c=c, d=d)).run("game")
    xs = np.linalg.solve(np.eye(3) + B @ B.T, B @ d - c)
    np.testing.assert_allclose(w["x"], xs, atol=1e-10)
    np.testing.assert_allclose(w["y"], B.T @ xs - d, atol=1e-10)
    assert w.converged


# ---------------------------------------------------------------- iterated selections and sampling

def test_recurrence_of_selections_matches_proximal_iterates():
    c = np.array([1.0, 2.0])
    X = Program("""
x[k] = @[z: [2]] ||z - c||^2 + 4 ||z - x[k-1]||^2
x[0] = zeros(2)
x via adam(0.1, 300) iterations 10
""", data=dict(c=c)).eval("x")
    ref = [np.zeros(2)]
    for _ in range(10):
        ref.append((c + 4 * ref[-1]) / 5)
    np.testing.assert_allclose(X, np.array(ref), atol=1e-6)


def test_draw_matches_policy_and_is_fixed_within_a_context():
    logits = np.array([2.0, 0.0, -1.0, 1.0])
    SRC = "P = %[a] -l[a]\ns = draw(P, 20000)\ns2 = draw(P, 20000)"
    p = Program(SRC, data=dict(l=logits))
    s, s2 = p.eval("s"), p.eval("s2")
    probs = np.exp(logits) / np.exp(logits).sum()
    np.testing.assert_allclose(np.bincount(s, minlength=4) / len(s), probs, atol=0.01)
    np.testing.assert_allclose(np.bincount(s2, minlength=4) / len(s2), probs, atol=0.01)
    # separate call sites are independent samples, not copies (SEL-5) ...
    assert np.mean(s == s2) < 0.5
    # ... but the same site is reproducible: a fresh program draws the same s
    np.testing.assert_array_equal(s, Program(SRC, data=dict(l=logits)).eval("s"))


def test_grpo_surrogate_gradient_is_the_policy_gradient():
    from pathlib import Path
    C, K, G = 4, 5, 6
    r = rng(3)
    R = np.zeros((C, K))
    R[np.arange(C), r.integers(0, K, size=C)] = 1.0
    R[:, 0] += 0.5
    Wo = r.normal(size=(C, K))
    # the samples are hoisted to a top-level definition that both the SEL
    # surrogate and the NumPy reference read, because separate draw sites are
    # independent streams now (SEL-5) -- the surrogate's internal draw can no
    # longer be reconstructed from a second draw with the same arguments
    src = (Path(__file__).parent.parent / "examples" / "files" / "grpo" / "grpo.sel").read_text() + """
s3   = draw(pi(Wold, 3), G)
surh(W) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where R[g]   = r[3, s3[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, 3, s3[g]) - logp(Wold, 3, s3[g]))
gsur = '[W] surh(W)
sur  = surrogate(Wold, Wold, 3)
"""
    p = Program(src, data=dict(r=R, cs=np.arange(C), C=C, K=K, G=G, e=0.2, b=0.0,
                               W0=np.zeros((C, K)), Wold=Wo, W=Wo))
    s = p.eval("s3")
    Rg = R[3, s]
    A = (Rg - Rg.mean()) / (Rg.std() + 1e-6)
    pi = np.exp(Wo[3] - Wo[3].max())
    pi /= pi.sum()
    ref = np.zeros((C, K))
    for a_g, s_g in zip(A, s):
        ref[3] += a_g * (np.eye(K)[s_g] - pi) / G
    assert abs(p.eval("sur")) < 1e-12
    np.testing.assert_allclose(p.eval("gsur"), ref, atol=1e-12)


def test_where_block_takes_one_definition_per_line():
    p = Program("""
f(x) = a + b
  where a = x
        b = 2 x
v = f(3)
""")
    assert p.eval("v") == 9


def test_tensor_juxtaposed_with_function_scales_it():
    p = np.array([0.2, 0.3, 0.5])
    v = Program("v = +[i] p[i] log p[i]", data=dict(p=p)).eval("v")
    np.testing.assert_allclose(v, np.sum(p * np.log(p)), atol=1e-12)
    assert Program("f = 2 exp\nv = f 0").eval("v") == pytest.approx(2.0)


def test_quantifier_body_takes_the_comparison_at_run_time():
    p = Program("a = all[i] y[i] > 0\nb = any[i] y[i] > 3", data=dict(y=np.array([1.0, 2, 3])))
    assert bool(p.eval("a")) is True
    assert bool(p.eval("b")) is False


def test_zero_start_saddle_is_noted():
    A = rng(11).normal(size=(4, 2)) @ rng(12).normal(size=(2, 3))
    w = Program("mf = @[U: [4, 2], V: [2, 3]] ||A - U V||^2", data=dict(A=A)).run("mf")
    # the curvature check names the zero start for what it is: a saddle
    assert "saddle" in w.note and "seeds" in w.note
    assert w.converged is False
    w2 = Program("mf = @[U: [4, 2], V: [2, 3]] ||A - U V||^2\nmf via lbfgs seeds 0..3",
                 data=dict(A=A)).run("mf")
    assert w2.objective < 1e-8 and "saddle" not in w2.note


def test_objective_undefined_at_start_fails_with_guidance():
    with pytest.raises(SelError, match="starting point"):
        Program("fit = @[q: [3]] +[i] q[i] log q[i]").run("fit")


def test_warmup_and_cosine_decay_converge():
    r = rng(21)
    X = r.normal(size=(200, 4))
    yv = X @ np.array([1.0, -2.0, 0.5, 3.0]) + 0.05 * r.normal(size=200)
    p = Program("D = data(X, yv)\nfit = @ E[(x, y) ~ D] (y - x . ?w)^2\n"
                "fit via adam(0.1, 600) batch 32 warmup 60 decay cosine",
                data=dict(X=X, yv=yv))
    w = p.run("fit")
    ref = np.linalg.lstsq(X, yv, rcond=None)[0]
    assert np.max(np.abs(np.asarray(w["w"]) - ref)) < 0.05


def test_schedule_requires_a_stochastic_solver():
    with pytest.raises(SelError, match="warmup"):
        Program("fit = @ ||y - X ?w||^2\nfit via lbfgs warmup 10",
                data=dict(X=np.eye(3), y=np.ones(3))).run("fit")
    with pytest.raises(SelError, match="decay"):
        Program("fit = @ ||y - X ?w||^2\nfit via adam(0.1, 10) decay linear",
                data=dict(X=np.eye(3), y=np.ones(3))).run("fit")


def test_measure_samples_the_witness():
    r = rng(22)
    X = r.normal(size=(5000, 3))
    yv = X @ np.array([2.0, -1.0, 0.5]) + 0.1 * r.normal(size=5000)
    src = ("D = data(X, yv)\nfit = @ E[(x, y) ~ D] (y - x . ?w)^2\n"
           "fit via adam(0.05, 200) batch 32 measure 256")
    w = Program(src, data=dict(X=X, yv=yv)).run("fit")
    assert "256 sampled rows" in w.note
    w2 = Program(src, data=dict(X=X, yv=yv)).run("fit")
    assert w.objective == w2.objective          # the subsample is fixed, not fresh noise
    full = Program(src.replace(" measure 256", ""), data=dict(X=X, yv=yv)).run("fit")
    np.testing.assert_allclose(w["w"], full["w"], atol=1e-12)   # training is unchanged
    assert abs(w.objective - full.objective) < 0.05             # measurement is close


def test_f32_mode_via_environment():
    import os
    import subprocess
    import sys
    code = (
        "import numpy as np, sel, jax.numpy as jnp\n"
        "r = np.random.default_rng(0)\n"
        "X = r.normal(size=(50, 3)).astype(np.float32)\n"
        "y = (X @ np.array([1.0, -2.0, 0.5])).astype(np.float32)\n"
        "w = sel.Program('fit = @ ||y - X ?w||^2', data=dict(X=X, y=y)).run('fit', via='adam(0.05, 800)')\n"
        "err = float(np.max(np.abs(np.asarray(w['w']) - np.linalg.lstsq(X, y, rcond=None)[0])))\n"
        "print('dtype', np.asarray(w['w']).dtype, 'err', err)\n"
        "assert np.asarray(w['w']).dtype == np.float32, np.asarray(w['w']).dtype\n"
        "assert err < 1e-3, err\n"
    )
    env = {**os.environ, "SEL_F32": "1"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "dtype float32" in out.stdout


def test_measure_above_chunk_size_is_chunked_and_deterministic():
    r = rng(23)
    X = r.normal(size=(20000, 3))
    yv = X @ np.array([1.0, 2.0, -1.0]) + 0.1 * r.normal(size=20000)
    src = ("D = data(X, yv)\nfit = @ E[(x, y) ~ D] (y - x . ?w)^2\n"
           "fit via adam(0.05, 100) batch 32 measure 6000")   # 6000 > the 4096 chunk size
    w = Program(src, data=dict(X=X, yv=yv)).run("fit")
    w2 = Program(src, data=dict(X=X, yv=yv)).run("fit")
    assert np.isfinite(w.objective) and w.objective == w2.objective
    full = Program(src.replace(" measure 6000", ""), data=dict(X=X, yv=yv)).run("fit")
    assert abs(w.objective - full.objective) < 0.05


def test_newton_iterated_selection_matches_mirror_descent():
    """The reverse-KL proximal step has a closed form (multiplicative
    weights), so an iterated selection solved by Newton must track it --
    including with a gauge-singular Hessian (softmax logits)."""
    r = rng(30)
    C, K, eta = 4, 6, 0.7
    R, W0 = r.uniform(0, 1, size=(C, K)), 0.3 * r.normal(size=(C, K))
    src = """
pi(W, c)      = %[a] -W[c, a]
logp(W, c, a) = log pi(W, c) a
prompts = data(cs)
th[k] = @+[W: [C, K]] E[c ~ prompts] (E[a ~ pi(W, c)] R[c, a])
          - (1 / eta) E[a ~ pi(W, c)] (logp(W, c, a) - logp(th[k-1], c, a))
th[0] = W0
th via newton iterations 5
"""
    p = Program(src, data=dict(R=R, W0=W0, cs=np.arange(C), C=C, K=K, eta=eta))
    th = np.asarray(p.eval("th"))
    sm = lambda W: np.exp(W - W.max(1, keepdims=True)) / np.exp(W - W.max(1, keepdims=True)).sum(1, keepdims=True)
    for k in (1, 3, 5):
        np.testing.assert_allclose(sm(th[k]), sm(W0 + k * eta * R), atol=1e-6)


def test_solved_parameters_become_readable_names():
    """The README's promise: after p.run("fit"), the solution's names are in
    the program's scope, so p.eval("X w") works -- scalars included."""
    r = rng(31)
    X = r.normal(size=(30, 3))
    y = X @ np.array([1.0, -2.0, 0.5])
    p = Program("fit = @ ||y - X ?w||^2", data=dict(X=X, y=y))
    p.run("fit")
    np.testing.assert_allclose(p.eval("X w"), y, atol=1e-6)

    xs = np.linspace(-2, 3, 6)
    ys = 1.5 * xs ** 2 - 0.3 * xs + 1.1
    p2 = Program("D = data(xs, ys)\n"
                 "loss = @[a: R, b: R, c: R] E[(x, y2) ~ D] (a x^2 + b x + c - y2)^2\n"
                 "loss via lbfgs", data=dict(xs=xs, ys=ys))
    p2.run("loss")
    np.testing.assert_allclose(float(np.asarray(p2.eval("a + b + c"))), 2.3, atol=1e-4)

    # an existing definition is never clobbered by a colliding solution name
    p3 = Program("w = 7\nfit = @ ||y - X ?w||^2", data=dict(X=X, y=y))
    p3.run("fit")
    assert float(np.asarray(p3.eval("w"))) == 7.0


def test_solver_argument_mistakes_fail_with_guidance():
    with pytest.raises(SelError, match="lbfgs takes at most"):
        Program("fit = @ ||y - X ?w||^2\nfit via lbfgs(0.01, 500)",
                data=dict(X=np.eye(3), y=np.ones(3))).run("fit")


def test_data_shadowed_by_a_definition_warns():
    # examples now carry working defaults in the program; a driver that
    # still passes data for a defined name would silently change nothing,
    # which is how a conversion mistake hides -- say so loudly
    import warnings as w

    import sel
    from sel.parser import SelWarning

    with w.catch_warnings(record=True) as rec:
        w.simplefilter("always")
        sel.Program("a = 3.0\nf = @[x: R] (x - a)^2", data={"a": 7.0})
    msgs = [str(r.message) for r in rec if isinstance(r.message, SelWarning)]
    assert any("shadowed" in m and "edit(" in m for m in msgs)
