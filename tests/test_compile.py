"""Differential tests: compiled JAX code must reproduce the interpreter."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, load  # noqa: E402
from sel.compiler import CompileError, compile_file, compile_source  # noqa: E402

EX = Path(__file__).parent.parent / "examples" / "files"


def module_from(code, tmp_path, name):
    path = tmp_path / f"{name}.py"
    path.write_text(code)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def example_data():
    import subprocess
    import sys
    if not all((EX / f).exists() for f in ("data.npz", "corpus.txt", "imgs")):
        subprocess.run([sys.executable, str(EX / "make_data.py")], check=True)
    with np.load(EX / "data.npz") as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


@pytest.fixture(scope="module")
def compiled_programs(example_data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("compiled")
    code = compile_file(EX / "programs.sel", dict(example_data), samples=32)
    m = module_from(code, tmp, "programs_c")
    keys = [k for k in example_data if k in m.program.__kwdefaults__ or True]
    ns = m.program(**{k: example_data[k] for k in example_data
                      if k in m.program.__code__.co_varnames[:m.program.__code__.co_kwonlyargcount]})
    interp = load(EX / "programs.sel", dict(example_data), samples=32)
    return code, ns, interp


def test_least_squares_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    np.testing.assert_allclose(ns.fit_solve()[0]["w"], interp.run("fit")["w"], atol=1e-10)


def test_svm_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    params, info = ns.svm_solve()
    w = interp.run("svm")
    assert info["objective"] == pytest.approx(w.objective, rel=1e-6)


def test_kmeans_multistart_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    params, info = ns.km_solve()
    assert info["objective"] == pytest.approx(interp.run("km").objective, rel=1e-6)


def test_mpc_recurrence_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    np.testing.assert_allclose(ns.mpc_solve()[0]["u"], interp.run("mpc")["u"], atol=1e-9)


def test_gaussian_likelihood_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    p, _ = ns.ml_solve()
    w = interp.run("ml")
    np.testing.assert_allclose(p["mu"], w["mu"], atol=1e-8)
    np.testing.assert_allclose(p["ls"], w["ls"], atol=1e-8)


def test_attention_matches_interpreter(compiled_programs):
    _, ns, interp = compiled_programs
    np.testing.assert_allclose(ns.A(), interp.eval("A"), atol=1e-12)


def test_classifier_trains_and_predictions_use_trained_weights(compiled_programs, example_data):
    _, ns, _ = compiled_programs
    _, info = ns.clf_solve()
    assert info["objective"] < 1e-4
    assert np.mean(np.asarray(ns.pred()).argmax(1) == example_data["Ym"]) == 1.0


def test_unsupported_definitions_become_explicit_stubs(compiled_programs):
    code, ns, interp = compiled_programs
    # a bare @ inside an expression still needs explicit shapes to compile
    assert "Not compiled" in code and "R:" in code
    with pytest.raises(NotImplementedError, match="bare @"):
        ns.R(0.1)
    # min-max games compile now (gradient descent-ascent as one lax.scan)
    params, info = ns.game_solve()
    w = interp.run("game")
    np.testing.assert_allclose(np.asarray(params["x"]), np.asarray(w["x"]), atol=1e-9)
    np.testing.assert_allclose(np.asarray(params["y"]), np.asarray(w["y"]), atol=1e-9)


def test_learning_file_text_and_images(example_data, tmp_path):
    code = compile_file(EX / "learning.sel")
    m = module_from(code, tmp_path, "learning_c")
    ns = m.program(base_dir=str(EX))
    _, info = ns.chars_solve()
    interp = load(EX / "learning.sel")
    assert info["objective"] == pytest.approx(interp.run("chars").objective, abs=0.02)
    ns.fit_solve()
    assert float(ns.acc()) == 1.0


def test_grpo_compiled_curve_equals_interpreted(tmp_path):
    C, K, G = 32, 16, 8
    r = np.random.default_rng(100)
    R = np.zeros((C, K))
    R[np.arange(C), r.integers(0, K, size=C)] = 1.0
    data = dict(r=R, cs=np.arange(C), C=C, K=K, G=G, e=0.2, b=0.04, W0=np.zeros((C, K)))
    src = (EX.parent / "grpo" / "grpo.sel").read_text()
    m = module_from(compile_source(src, data, name="grpo", strict=True), tmp_path, "grpo_c")
    compiled = np.asarray(m.program(**data, seed=3).curve())
    interpreted = Program(src, data=data, seed=3).eval("curve")
    np.testing.assert_allclose(compiled, interpreted, atol=1e-12)


def test_skipped_selection_stubs_say_why(tmp_path):
    code = compile_source('fit = @ ||?w - images("nowhere")||^2')
    ns = module_from(code, tmp_path, "skipped_c").program()
    for f in (ns.fit, ns.fit_solve, ns.fit_objective, ns.fit_init):
        with pytest.raises(NotImplementedError, match="fit not compiled: .*nowhere"):
            f()


def test_strict_mode_raises():
    with pytest.raises(CompileError, match="min-max"):
        compile_source("game = @[x: [2]] ^[y: [2]] x . y st x[0] >= 0", strict=True)


def test_generated_code_runs_without_sel(tmp_path):
    code = compile_source("fit = @ ||y - X ?w||^2", dict(X=np.eye(3), y=np.ones(3)), name="lsq")
    assert "from sel" not in code and "import sel" not in code


def test_vae_style_program_compiles_and_matches(tmp_path):
    """Modules parameterising N(mu, s), nested E with a run-time draw shape,
    KL against a bare N, and a strategy `samples` override."""
    r = np.random.default_rng(7)
    X = np.where(r.integers(0, 2, size=120), 2.0, -2.0)[:, None] + 0.4 * r.normal(size=(120, 1))
    src = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
enc_m = lin(1, 1)
enc_s = lin(1, 1)
dec   = lin(1, 4) >> tanh >> lin(4, 1)
Xd = data(X)
elbo = @+ E[x ~ Xd] ((E[z ~ N(enc_m x, exp(enc_s x))] log N(dec z, 0.5) x)
         - KL(N(enc_m x, exp(enc_s x)), N))
elbo via adam(0.02, 60) batch 32 samples 8
"""
    m = module_from(compile_source(src, dict(X=X), name="vae", strict=True), tmp_path, "vae_c")
    ns = m.program(X=X)
    params, info = ns.elbo_solve()
    w = Program(src, data=dict(X=X)).run("elbo")
    assert float(ns.elbo_objective(params)) == pytest.approx(w.objective, rel=1e-9)


def test_module_init_order_is_declaration_order(tmp_path):
    """A body that reads its parameters out of declaration order (W2 before
    W1) must still initialise them identically in the interpreter and the
    compiled code: keys are drawn at instantiation, in declaration order."""
    r = np.random.default_rng(5)
    X, Y = r.normal(size=(40, 3)), r.integers(0, 2, size=40)
    src = """
blk(n, h, m) ? W1[h, n], b1[h], W2[m, h], b2[m] = \\x. W2 relu(W1 x + b1) + b2
net = blk(3, 8, 2)
D   = data(X, Y)
fit = @ E[(x, y) ~ D] xent(net x, y)
fit via adam(0.05, 40)
"""
    data = dict(X=X, Y=Y)
    m = module_from(compile_source(src, data, name="order", strict=True), tmp_path, "order_c")
    ns = m.program(X=X, Y=Y)
    init = ns.fit_init()["blk0"]
    interp = Program(src, data=data)
    w = interp.run("fit", via="adam(0.05, 0)")        # 0 steps: the initial parameters
    for name in ("W1", "b1", "W2", "b2"):
        np.testing.assert_array_equal(init[name], w[f"blk0.{name}"])
    params, info = ns.fit_solve()
    full = interp.run("fit")
    assert info["objective"] == pytest.approx(full.objective, rel=1e-9)


def test_schedule_and_measure_compile_identically(tmp_path):
    r = np.random.default_rng(9)
    X = r.normal(size=(600, 3))
    y = X @ np.array([1.0, -1.0, 2.0]) + 0.1 * r.normal(size=600)
    src = ("D = data(X, y)\nfit = @ E[(x, y2) ~ D] (y2 - x . ?w)^2\n"
           "fit via adam(0.05, 80) batch 16 warmup 10 decay cosine measure 128")
    data = dict(X=X, y=y)
    m = module_from(compile_source(src, data, name="sched", strict=True), tmp_path, "sched_c")
    ns = m.program(X=X, y=y)
    params, info = ns.sched_solve() if hasattr(ns, "sched_solve") else ns.fit_solve()
    w = Program(src, data=data).run("fit")
    assert info["objective"] == pytest.approx(w.objective, rel=1e-12)
    assert info["grad_norm"] == pytest.approx(w.grad_norm, rel=1e-9)


def test_strategy_args_stay_arguments(tmp_path):
    # compiled with example lr=0.05, run at lr=0.4: the solve must follow the
    # argument passed to program(), not the value seen at compile time
    src = "fit = @[x: [1]] ||x - 1||^2\nfit via sgd(lr, 5)"
    m = module_from(compile_source(src, {"lr": 0.05}, name="lrprog", strict=True),
                    tmp_path, "lr_c")
    for lr in (0.05, 0.4):
        w = Program(src, data={"lr": lr}).run("fit")
        x = m.program(lr=lr).fit()
        np.testing.assert_allclose(np.asarray(x), np.asarray(w["x"]), rtol=1e-12)
