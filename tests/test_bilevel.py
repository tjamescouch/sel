"""The bilevel suite: outer selections differentiate through inner ones, each
answer is a closed form, and compiled JAX agrees with the interpreter past
1e-12 (the oscillator is the acceptance test for compiled nested selections
and coupled recurrences)."""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
from sel.compiler import compile_file  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "bilevel"


@pytest.fixture(scope="module")
def data():
    if not (EX / "data.npz").exists():
        subprocess.run([sys.executable, str(EX / "make_data.py")], check=True)
    with np.load(EX / "data.npz") as z:
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def compiled(stem, data, tmp_path):
    out = tmp_path / f"{stem}_c.py"
    compile_file(EX / f"{stem}.sel", data, out=str(out), strict=True)
    spec = importlib.util.spec_from_file_location(f"{stem}_c", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.program(**data)


def test_oscillator_recovers_the_plant_and_compiles(data, tmp_path):
    p = sel.load(EX / "oscillator.sel", data)
    w = p.run("identify")
    assert w.converged and w.objective < 1e-16
    np.testing.assert_allclose(np.asarray(w["g"]), [0.4, 2.5], atol=1e-7)
    assert w.inner and w.inner[0].label == "v_star" and w.inner[0].converged

    ns = compiled("oscillator", data, tmp_path)
    params, info = ns.identify_solve()
    np.testing.assert_allclose(np.asarray(params["g"]), np.asarray(w["g"]), atol=1e-12)
    # the same non-optimal point through both pipelines, inner solve included
    probe_i = float(np.asarray(p.eval("loss(0.3, 2.0, v_star(0.3, 2.0))")))
    probe_c = float(ns.loss(0.3, 2.0, ns.v_star(0.3, 2.0)))
    assert abs(probe_i - probe_c) <= 1e-12 * (1 + abs(probe_i))


def test_hypertune_matches_ridge_closed_form(data, tmp_path):
    import scipy.optimize as so
    p = sel.load(EX / "hypertune.sel", data)
    w = p.run("tune")
    assert w.converged and w.violation <= 1e-9
    l_sel = float(np.asarray(w["l"]))
    Xtr, ytr, Xva, yva, d = (data[k] for k in ("Xtr", "ytr", "Xva", "yva", "d"))
    ridge = lambda l: np.linalg.solve(Xtr.T @ Xtr + l * np.eye(d), Xtr.T @ ytr)
    ref = so.minimize_scalar(lambda l: float(np.sum((yva - Xva @ ridge(l)) ** 2)),
                             bounds=(1e-9, 1e4), method="bounded",
                             options={"xatol": 1e-10}).x
    np.testing.assert_allclose(l_sel, ref, atol=1e-5)
    np.testing.assert_allclose(np.asarray(p.eval("R(l)")), ridge(l_sel), atol=1e-9)

    ns = compiled("hypertune", data, tmp_path)
    _, info = ns.tune_solve()
    assert abs(info["objective"] - w.objective) <= 1e-12 * (1 + abs(w.objective))


def test_imaml_matches_the_quadratic_closed_form(data, tmp_path):
    p = sel.load(EX / "imaml.sel", data)
    w = p.run("meta")
    assert w.converged
    mu = 2.0
    ref = ((1 + mu) * data["THva"].mean(axis=0) - data["THtr"].mean(axis=0)) / mu
    np.testing.assert_allclose(np.asarray(w["th"]), ref, atol=1e-7)

    ns = compiled("imaml", data, tmp_path)
    params, _ = ns.meta_solve()
    np.testing.assert_allclose(np.asarray(params["th"]), np.asarray(w["th"]), atol=1e-9)
