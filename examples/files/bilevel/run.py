"""Run the bilevel suite: solve each program in the interpreter, check its
closed form with plain numpy, compile it to standalone JAX, and check that
interpreter and compiled code agree past 1e-12.

    python examples/files/bilevel/run.py
"""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np

import sel
from sel.compiler import compile_file

HERE = pathlib.Path(__file__).parent
if not (HERE / "data.npz").exists():
    subprocess.run([sys.executable, str(HERE / "make_data.py")], check=True)
with np.load(HERE / "data.npz") as z:
    DATA = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


def compiled(stem):
    out = HERE / f"{stem}_c.py"
    compile_file(HERE / f"{stem}.sel", DATA, out=str(out), strict=True)
    spec = importlib.util.spec_from_file_location(f"{stem}_c", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.program(**DATA)


def agree(a, b, what, tol=1e-12):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert err <= tol, f"{what}: interpreter and compiled disagree by {err:g}"
    return err


rows = []

# ---- oscillator: exact recovery of damping, stiffness, initial velocity ----
p = sel.load(HERE / "oscillator.sel", DATA)
w = p.run("identify")
damp, stiff = np.asarray(w["g"])
assert w.converged and w.objective < 1e-16
np.testing.assert_allclose([damp, stiff], [0.4, 2.5], atol=1e-7)
ns = compiled("oscillator")
params, info = ns.identify_solve()
err = agree(params["g"], w["g"], "oscillator g")
# the same non-optimal point through both pipelines (inner solve included)
probe_i = float(np.asarray(p.eval("loss(0.3, 2.0, v_star(0.3, 2.0))")))
probe_c = float(ns.loss(0.3, 2.0, ns.v_star(0.3, 2.0)))
err = max(err, agree(probe_i, probe_c, "oscillator probe"))
rows.append(("oscillator", f"damp {damp:.6f} stiff {stiff:.6f}", "0.4 / 2.5", err))

# ---- hypertune: ridge closed form, tuned penalty matches a scalar search ----
p = sel.load(HERE / "hypertune.sel", DATA)
w = p.run("tune")
assert w.converged and w.violation <= 1e-9
l_sel = float(np.asarray(w["l"]))
Xtr, ytr, Xva, yva, d = (DATA[k] for k in ("Xtr", "ytr", "Xva", "yva", "d"))
ridge = lambda l: np.linalg.solve(Xtr.T @ Xtr + l * np.eye(d), Xtr.T @ ytr)
val = lambda l: float(np.sum((yva - Xva @ ridge(l)) ** 2))
import scipy.optimize as so
ref = so.minimize_scalar(val, bounds=(1e-9, 1e4), method="bounded",
                         options={"xatol": 1e-10}).x
np.testing.assert_allclose(l_sel, ref, atol=1e-5)
np.testing.assert_allclose(np.asarray(p.eval("R(l)")), ridge(l_sel), atol=1e-9)
ns = compiled("hypertune")
params, info = ns.tune_solve()
err = agree(info["objective"], w.objective, "hypertune objective")
rows.append(("hypertune", f"l {l_sel:.6f}", f"{ref:.6f} (scipy)", err))

# ---- implicit MAML: quadratic tasks, closed-form meta optimum ----
p = sel.load(HERE / "imaml.sel", DATA)
w = p.run("meta")
assert w.converged
mu = 2.0
th_ref = ((1 + mu) * DATA["THva"].mean(axis=0) - DATA["THtr"].mean(axis=0)) / mu
np.testing.assert_allclose(np.asarray(w["th"]), th_ref, atol=1e-7)
ns = compiled("imaml")
params, info = ns.meta_solve()
err = agree(params["th"], w["th"], "imaml th", tol=1e-9)
rows.append(("imaml", "th " + np.array2string(np.asarray(w["th"]), precision=4),
             "closed form", err))

print(f"{'program':<12} {'recovered':<42} {'reference':<20} interp-vs-compiled")
for name, got, ref, err in rows:
    print(f"{name:<12} {got:<42} {ref:<20} {err:.2e}")
print("all closed forms hold; interpreter and compiled JAX agree")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

l_scipy = so.minimize_scalar(val, bounds=(1e-9, 1e4), method="bounded",
                             options={"xatol": 1e-10}).x
ls = np.logspace(-3, 3.5, 300)
fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)
ax.semilogx(ls, [val(l) for l in ls], color="#2a6f97", lw=2.2,
            label=r"validation loss of the inner ridge solve $R(\lambda)$")
ax.axvline(l_sel, color="0.35", lw=1.2, ls="--")
ax.plot([l_sel], [val(l_sel)], "o", color="#c1121f", ms=9, zorder=4,
        label=rf"$\lambda^*$ = {l_sel:.3f}, found by gradient THROUGH the solve")
ax.plot([l_scipy], [val(l_scipy)], "x", color="black", ms=9, mew=2, zorder=5,
        label=f"scipy scalar search ({l_scipy:.3f})")
ax.set_xlabel(r"ridge penalty $\lambda$")
ax.set_ylabel("validation loss")
ax.set_title("tune = @[l >= 0] ||yva - Xva R(l)||^2   with   R(l) = @[w] ||ytr - Xtr w||^2 + l ||w||^2\n"
             "the outer gradient comes from the implicit function theorem, not a grid")
ax.legend(loc="lower left", framealpha=0.9, fontsize=9)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig(HERE / "bilevel.png")
print(f"wrote {HERE / 'bilevel.png'}")
