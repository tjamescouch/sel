"""The benchmark's cases: each example whose reference solves the same problem.

A case is the example's own SEL program and its own reference.py, called the
way the example's run.py calls them; nothing here re-implements either side.
Each side returns a vector of the numbers the example's check compares, so
the benchmark can show both sides reached the same answer.

`prepare` builds what both sides are given (data, grids, quotes) and is not
timed. Building the SEL Program is timed: parsing and compiling the program
are part of what SEL costs.
"""
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

FILES = Path(__file__).resolve().parent.parent


@dataclass
class Case:
    what: str                       # the problem, in a line
    fair: str                       # how like-for-like it is, and what differs
    prepare: Callable               # () -> ctx; untimed
    sel: Callable                   # ctx -> vector
    ref: Callable                   # ctx -> vector
    tol: float                      # the example's own agreement test
    kind: str = "fair"              # fair | caveat (see `fair`)
    ref_on: str = "cpu"             # where the reference runs: cpu, or jax (follows SEL)
    metric: str = "max"             # max |a - b|, or "rel": ||a - b|| / ||b||

    def agree(self, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape:
            return f"shapes differ {a.shape} {b.shape}"
        if self.metric == "rel":
            d, how = float(np.linalg.norm(a - b) / np.linalg.norm(b)), "relative difference"
        else:
            d, how = (float(np.max(np.abs(a - b))) if a.size else 0.0), "max abs diff"
        return f"{'agree' if d <= self.tol else 'DIFFER'}: {how} {d:.1e} (tol {self.tol:.0e})"


def summary(x):
    return np.asarray(x, float).ravel().tolist()


def example(name):
    """The example's reference.py and run.py, imported from its folder as
    run.py itself would see them (each case runs in its own process)."""
    d = FILES / name
    sys.path.insert(0, str(d))
    ref = importlib.import_module("reference")
    spec = importlib.util.spec_from_file_location(f"{name}_run", d / "run.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return d, ref, run


def _sel():
    import sel
    return sel


def once(c, build):
    """The program, built on the first call in this process and kept: COLD
    pays for building it, and WARM solves the same program again, the way a
    user re-runs a selection. A rebuilt program would be traced and
    compiled again on every repetition."""
    if "_program" not in c:
        c["_program"] = build()
    return c["_program"]


def evaluated(path, names):
    """Values a program defines (its data, grids, operators), computed in a
    separate process and cached, so that preparing a case never imports JAX
    or compiles anything in the process being timed."""
    import hashlib
    import subprocess
    import tempfile
    key = hashlib.sha1(f"{path}{names}{Path(path).read_text()}".encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / "sel-bench" / f"{key}.npz"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        code = ("import sys, numpy as np, sel\n"
                "p = sel.load(sys.argv[1])\n"
                "np.savez(sys.argv[2], **{n: np.asarray(p.eval(n)) for n in sys.argv[3:]})")
        subprocess.run([sys.executable, "-c", code, str(path), str(out), *names], check=True)
    with np.load(out) as z:
        return {n: z[n] for n in names}


# ---------------------------------------------------------------- the cases
def _ring():
    d, ref, run = example("ring")
    return dict(src=(d / "ring.sel").read_text(), ref=ref)


def _lqr():
    d, ref, run = example("lqr")
    return dict(src=(d / "lqr.sel").read_text(), ref=ref)


def _chirp():
    d, ref, run = example("chirp")
    return dict(src=(d / "chirp.sel").read_text(), ref=ref, start=run.STARTS["two"])


def _chirp_sel(c):
    w = once(c, lambda: _sel().Program(c["src"])).run("two")
    return [float(w[n]) for n in "abdwpqez"]


def _arbitrage():
    d, ref, run = example("arbitrage")
    q = ref.quotes(0.005)
    return dict(src=run.SRC, ref=ref, q=q, lit=run.literal(q))


def _bell():
    d, ref, run = example("bell")
    return dict(src=(d / "bell.sel").read_text(), ref=ref, run=run)


def _bell_sel(c):
    p = once(c, lambda: _sel().Program(c["src"]).edit(bead=f"bead = {c['run'].BEAD}"))
    return [np.sqrt(2.0 * float(p.run(m, start={v: c["ref"].mode_seed(k)}).objective))
            for m, v, k in c["run"].MODES]


def _blowup():
    d, ref, run = example("blowup")
    ys = np.linspace(0.0, ref.L, 121)
    br = {n: b for n, b, _ in ref.MODES}["mode1"]
    return dict(src=(d / "blowup.sel").read_text(), ref=ref, ys=ys, br=br)


def _overdrive():
    d, ref, run = example("overdrive")
    return dict(src=(d / "overdrive.sel").read_text(), ref=ref, run=run)


def _overdrive_sel(c):
    w = once(c, lambda: _sel().Program(c["src"]).edit(Vin="Vin = 0.25")).run("overdrive")
    return np.asarray(w.fn("u")(c["run"].TS))


def _frontier():
    d, ref, run = example("frontier")
    mu, S, rts = run.setup()
    return dict(src=(d / "frontier.sel").read_text(), ref=ref, run=run, mu=mu, S=S, rts=rts)


def _frontier_sel(c):
    p = once(c, lambda: _sel().Program(c["src"], data=dict(N=c["run"].N, mu=c["mu"], S=c["S"],
                                           rt=float(c["rts"][0]), rf=c["run"].RF)))
    return np.asarray(p.sweep("long", rt=list(c["rts"]))["w"])


def _reforming():
    d, ref, run = example("reforming")
    v = evaluated(d / "reforming.sel", ["low", "high"])
    return dict(path=d / "reforming.sel", ref=ref, run=run, low=v["low"], high=v["high"])


def _reforming_sel(c):
    s = once(c, lambda: _sel().load(c["path"])).sweep("eq", T=[float(t) for t in c["run"].TS],
                                     P=[float(q) for q in c["run"].PS])
    return np.asarray(s["n"])


def _solitons():
    d, ref, run = example("solitons")
    return dict(path=d / "solitons.sel", ref=ref)


def _swarm():
    d, ref, run = example("swarm")
    sd, sl, smin, _, _ = ref.instance(8, 24, 0.75 * np.pi, 0.46)
    return dict(src=(d / "swarm.sel").read_text(), ref=ref, sd=sd, sl=sl, smin=smin)


def _transport():
    d, ref, run = example("transport")
    return dict(path=d / "transport.sel", ref=ref, run=run, data=run.setup())


def _transport_sel(c):
    p = once(c, lambda: _sel().load(c["path"], data=c["data"]))
    p.run("plan")
    return [float(p.eval("ot"))]


def _transport_ref(c):
    x = c["data"]
    P, C, _ = c["ref"].sinkhorn(x["X"], x["Y"], x["a"], x["b"], c["run"].EPS)
    return [float((P * C).sum())]


def _turing():
    d, ref, run = example("turing")
    A, U0, V0 = run.setup()
    f, k = run.REGIMES[0][1], run.REGIMES[0][2]
    return dict(ref=ref, run=run, A=A, U0=U0, V0=V0, f=f, k=k, steps=400)


def _turing_sel(c):
    p = c["run"].program(c["U0"], c["V0"], c["f"], c["k"])
    return np.asarray(p.eval(f"V[{c['steps']}]"))


def _turing_ref(c):
    r = c["run"]
    return c["ref"].rollout(c["U0"], c["V0"], c["A"], r.DT, r.DU, r.DV, c["f"], c["k"], c["steps"])[1]


def _flow():
    d, ref, run = example("flow")
    x = evaluated(d / "flow.sel", ["w0", "nu", "dt", "m"])
    return dict(d=d, ref=ref, steps=500, w0=x["w0"], nu=float(x["nu"]), dt=float(x["dt"]),
                m=int(x["m"]))


def _flow_sel(c):
    p = _sel().load(c["d"] / "flow.sel").edit(T=f"T = {c['steps']}")
    return np.asarray(p.eval(f"vort({c['steps']})"))


def _flow_ref(c):
    return c["ref"].run(c["w0"], c["nu"], c["dt"], c["steps"], c["m"])

def _video():
    d, ref, run = example("video")
    frames, masks, pan, qv = run.setup()
    Ix, Iy, It = ref.hs_terms(frames[7], frames[8])
    return dict(src=(d / "video.sel").read_text(), ref=ref, run=run, Ix=Ix, Iy=Iy, It=It,
                n=frames[7].shape[0])


def _video_sel(c):
    w = once(c, lambda: _sel().Program(c["src"], data={"Ix": c["Ix"], "Iy": c["Iy"], "It": c["It"],
                                       "n": c["n"], "lam": c["run"].LAM})).run("flow")
    return np.stack([np.asarray(w.values["u"]), np.asarray(w.values["v"])], -1)


def _schmitt():
    d, ref, run = example("schmitt")
    return dict(src=(d / "schmitt.sel").read_text(), ref=ref, run=run)


def _schmitt_sel(c):
    P, TS = c["run"].PARAMS, c["run"].TS
    p = once(c, lambda: _sel().Program(c["src"]))
    w = p.run("plain")
    w2 = p.run("schmitt", start={"h": np.asarray(w.values["h"].coefficients)})
    return [P["Vdd"] + TS * np.asarray(x.fn("h")(TS)) for x in (w, w2)]


def _schmitt_ref(c):
    P, TS = c["run"].PARAMS, c["run"].TS
    return [c["ref"].integrate(P, b, TS) for b in (0.0, P["beta_s"])]


def _denoise():
    d, ref, run = example("denoise")
    v = evaluated(d / "denoise.sel", ["y", "D", "DT"])
    return dict(src=(d / "denoise.sel").read_text(), ref=ref, y=v["y"], D=v["D"], DT=v["DT"])


def _ct():
    d, ref, run = example("ct")
    data = ref.make_data()
    return dict(src=(d / "ct.sel").read_text(), ref=ref, d=data)


def _ct_sel(c):
    p = once(c, lambda: _sel().Program(c["src"], data=c["d"]))
    return [np.asarray(p.run(k)["x"]) for k in ("ridge", "tvct")]


def _ct_ref(c):
    A = c["ref"].projector(c["d"])          # SEL builds its projector too, inside the program
    return [c["ref"].ridge(c["d"], A), c["ref"].tv(c["d"], A)[0]]


def _soapfilm():
    d, ref, run = example("soapfilm")
    xs = np.linspace(0, 1, run.N + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return dict(path=d / "soapfilm.sel", ref=ref, g=ref.boundary(X, Y), N=run.N)


def _paths():
    d, ref, run = example("paths")
    data, cst, start, goal = run.setup()
    return dict(src=(d / "paths.sel").read_text(), ref=ref, data=data, c=cst, goal=goal)


def _paths_lp_sel(c):
    w = once(c, lambda: _sel().Program(c["src"], data=c["data"])).run("field")
    u = np.asarray(w["u"])
    return u - u[c["goal"]]


def _circuit():
    d, ref, run = example("circuit")
    return dict(src=(d / "rectifier.sel").read_text(), ref=ref,
                ts=np.linspace(0, ref.T_END, 801))


def _circuit_sel(c):
    r = c["ref"]
    w = once(c, lambda: _sel().Program(c["src"], data=dict(C=r.C_F, R=r.R_LOAD, Vm=r.VM, isat=r.ISAT_R,
                                           vt=r.VT_R, T=r.T_END))).run("tran")
    return c["ts"] * np.asarray(w["h"](c["ts"]))


def _tline():
    d, ref, run = example("tline")
    return dict(src=(d / "fano.sel").read_text(), ref=ref)


def _aufbau():
    d, ref, run = example("aufbau")
    return dict(path=d / "aufbau.sel", ref=ref)


def _aufbau_sel(c):
    p = once(c, lambda: _sel().load(c["path"]))          # z3p is held orthogonal to z2p's solution
    return [float(p.run(n).objective) for n in ("z2p", "z3p")]


def _maxwell():
    d, ref, run = example("maxwell")
    # the Yee grid's step and staggering, which the comparison samples SEL's
    # field at; computing them runs the reference once, before any timing
    _, _, _, cc, vv, dt = ref.yee_fdtd(240, run.TEND, run.OM, run.SIG)
    return dict(path=d / "maxwell.sel", ref=ref, run=run, c=cc, v=vv, dt=dt)


def _maxwell_sel(c):
    w = once(c, lambda: _sel().load(c["path"])).run("em")
    fns = [w.fn(nm, grid=True) for nm in ("f1", "f2", "f3")]
    return np.concatenate([np.ravel(a) for a in c["ref"].eval_at_yee(
        *fns, 240, c["run"].TEND, c["dt"], c["c"], c["v"])])


def _maxwell_ref(c):
    r = c["run"]
    return np.concatenate([np.ravel(a) for a in c["ref"].yee_fdtd(240, r.TEND, r.OM, r.SIG)[:3]])


def _tsp():
    d, ref, run = example("tsp")
    return dict(ref=ref, run=run, C=ref.make_cities(run.N, run.SEED))


def _tsp_sel(c):
    y, _ = c["run"].anneal(c["C"], int(2.5 * c["run"].N))
    order, _ = c["ref"].read_tour(c["C"], y)
    return [c["ref"].tour_length(c["C"], order)]


# -- references written inline in a script-style run.py (no reference.py):
#    the lines are copied here unchanged, and the source line is named

def _pendulum():
    d = FILES / "pendulum"
    return dict(src=(d / "pendulum.sel").read_text(), ts=np.linspace(0, 20.0, 600)[::24])


def _pendulum_sel(c):
    u = once(c, lambda: _sel().Program(c["src"]).edit(th0="th0 = 2.4")).run("swing")["th"]
    return [float(u(t)) for t in c["ts"]]


def _pendulum_ref(c):
    from scipy.integrate import solve_ivp      # pendulum/run.py, lines 25-26
    C, T = 0.25, 20.0
    return solve_ivp(lambda t, y: [y[1], -C * y[1] - np.sin(y[0])],
                     (0, T), [2.4, 0.0], t_eval=c["ts"], rtol=1e-10, atol=1e-10).y[0]


def _schrodinger():
    import numpy.polynomial.chebyshev as Ch
    d = FILES / "schrodinger"
    L = 6.0                                     # schrodinger/run.py, lines 17-35
    g = lambda x: np.exp(-x ** 2 / 2)
    start = lambda f: Ch.chebinterpolate(lambda s: f(L * s), 47)
    return dict(path=d / "schrodinger.sel", L=L,
                starts={"w0": ("v0", start(lambda x: g(x - 2) + g(x + 2))),
                        "w1": ("v1", start(lambda x: g(x - 2) - g(x + 2)))})


def _schrodinger_sel(c):
    p = once(c, lambda: _sel().load(c["path"]))
    return [float(p.run(n, start={v: s}).objective) for n, (v, s) in c["starts"].items()]


def _schrodinger_ref(c):
    from scipy.linalg import eigh_tridiagonal  # schrodinger/run.py, lines 65-70
    n, L = 4000, c["L"]
    xg = np.linspace(-L, L, n)
    h = xg[1] - xg[0]
    Vw = (xg ** 2 - 4) ** 2 / 8
    return eigh_tridiagonal(1.0 / h ** 2 + Vw, -0.5 / h ** 2 * np.ones(n - 1),
                            select="i", select_range=(0, 1))[0]


def _trefoil():
    return dict(src=(FILES / "trefoil" / "trefoil.sel").read_text())


def _trefoil_ref(c):
    from scipy.fft import dstn, idstn          # trefoil/run.py, lines 18-48
    M, SIGMA = 120, 0.08
    t = np.linspace(0, 2 * np.pi, M, endpoint=False)
    cx = 0.5 + 0.13 * (np.sin(t) + 2 * np.sin(2 * t))
    cy = 0.5 + 0.13 * (np.cos(t) - 2 * np.cos(2 * t))
    cz = 0.5 + 0.22 * (-np.sin(3 * t))
    n = 64
    g = np.arange(1, n + 1) / (n + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    rho = np.zeros_like(X)
    for k in range(M):
        rho += np.exp(-((X - cx[k]) ** 2 + (Y - cy[k]) ** 2 + (Z - cz[k]) ** 2)
                      / (2 * SIGMA ** 2))
    rho /= M
    lam = (np.pi * np.arange(1, n + 1)) ** 2
    U = idstn(dstn(rho, type=1)
              / (lam[:, None, None] + lam[None, :, None] + lam[None, None, :]), type=1)
    return [float(-0.5 * np.sum(rho * U) * (1.0 / (n + 1)) ** 3)]


def _optimizers():
    return dict(src=(FILES / "optimizers" / "optimizers.sel").read_text())


def _optimizers_sel(c):
    return np.asarray(once(c, lambda: _sel().Program(c["src"])).run("fit")["p"])


def _optimizers_ref(c):
    grad = lambda q: np.array([-2 * (1 - q[0]) - 400 * q[0] * (q[1] - q[0] ** 2),
                               200 * (q[1] - q[0] ** 2)])   # optimizers/run.py, lines 27-32
    x, m = np.array([-1.5, 1.8]), np.zeros(2)
    for _ in range(500):
        m = 0.95 * m + grad(x)
        x = x - 0.0015 * m
    return x


def _nurbs():
    d, ref, run = example("nurbs")
    return dict(src=(d / "nurbs.sel").read_text(), ref=ref)


def _nurbs_sel(c):
    w = once(c, lambda: _sel().Program(c["src"])).run("nurbs")
    return np.concatenate([[float(w.objective)], np.ravel(w["P"]), np.exp(np.ravel(w["lw"]))])


def _nurbs_ref(c):
    P, W, obj = c["ref"].solve_nurbs_scipy()
    return np.concatenate([[obj], np.ravel(P), np.ravel(W)])


def _magnet():
    d, ref, run = example("magnet")
    return dict(d=d, ref=ref, run=run)


def _magnet_sel(c):
    p = _sel().load(c["d"] / "magnet.sel")            # the file as written: rows 0 to 39 of 640
    return np.stack([np.asarray(p.eval("sx"))[-1], np.asarray(p.eval("sy"))[-1]])[:, ::8, ::16]


def _magnet_ref(c):
    r = c["run"]
    x0, y0 = c["ref"].grid(r.N, r.HALF, np.arange(r.BAND))
    ex, ey = c["ref"].euler(x0, y0, r.STEPS, r.DT, r.EVERY)
    return np.stack([ex[-1], ey[-1]])[:, ::8, ::16]


def _thinfilm():
    d, ref, run = example("thinfilm")
    return dict(d=d, ref=ref)


def _thinfilm_sel(c):
    p = _sel().load(c["d"] / "thinfilm.sel")
    return np.stack([np.asarray(p.eval(n)) for n in ("red", "green", "blue")], -1)[::32, ::32]


def _thinfilm_ref(c):
    return c["ref"].colours(c["ref"].thickness())[::32, ::32]


CASES = {
    "ring": Case(
        "16 energy levels of a tight-binding ring (16x16 eigenproblem)",
        "both are dense eigensolvers on the same matrix; the problem is tiny, so this "
        "row measures SEL's fixed cost almost alone",
        _ring, lambda c: once(c, lambda: _sel().Program(c["src"])).run("ground").spectrum,
        lambda c: c["ref"].levels()[0], 1e-12),
    "lqr": Case(
        "40-step linear-quadratic regulator, 2 states",
        "SEL minimises the whole trajectory; the reference runs the Riccati recursion, "
        "an O(H) specialised algorithm: microseconds, so this is SEL's fixed cost",
        _lqr, lambda c: np.asarray(once(c, lambda: _sel().Program(c["src"])).run("lqr")["u"]).ravel(),
        lambda c: c["ref"].riccati_controls(), 1e-9),
    "chirp": Case(
        "nonlinear least squares, 160 samples, 8 parameters",
        "same start, same model; scipy least_squares (trust-region, tolerances 1e-15)",
        _chirp, _chirp_sel,
        lambda c: c["ref"].fit(c["start"])[0], 1e-6),
    "arbitrage": Case(
        "currency arbitrage LP, 4 currencies (16 unknowns)",
        "SEL's trade selection against scipy linprog (HiGHS); both solve the same LP",
        _arbitrage, lambda c: [float(once(c, lambda: _sel().Program(c["src"]).edit(Q=f"Q = {c['lit']}")).run("trade").objective)],
        lambda c: [c["ref"].best_profit(c["q"])], 2e-7),
    "bell": Case(
        "three lowest modes of a beaded string",
        "SEL runs three constrained minimisations over a Chebyshev basis; the reference "
        "is one tridiagonal eigensolve on a 4000-point grid. Different methods for the "
        "same numbers, and LAPACK's is the natural one",
        _bell, _bell_sel, lambda c: c["ref"].fd_eigs(c["run"].BEAD)[0], 1e-3, kind="caveat"),
    "blowup": Case(
        "second mode of a nonlinear eigenvalue BVP (Bratu-type)",
        "SEL solves the whole profile at once; the reference shoots with RK45 and a "
        "root finder, which suits 1-D problems best",
        _blowup, lambda c: [float(once(c, lambda: _sel().Program(c["src"])).run("mode1")["lam"])],
        lambda c: [c["ref"].exact_mode(c["br"], c["ys"])[0]], 1e-8),
    "overdrive": Case(
        "periodic steady state of a clipping op-amp circuit",
        "SEL solves for the periodic orbit directly; the reference marches 8 cycles of "
        "RK45 (rtol 1e-10) to reach it. Different routes; agreement is 1e-3",
        _overdrive, _overdrive_sel,
        lambda c: c["ref"].steady_state(dict(c["run"].BASE, Vin=0.25), c["run"].TS), 1e-3,
        kind="caveat"),
    "frontier": Case(
        "long-only mean-variance frontier, 8 assets, 12 target returns",
        "the same 12 QPs; scipy SLSQP (ftol 1e-12) one at a time from an equal mix",
        _frontier, _frontier_sel,
        lambda c: np.stack([c["ref"].long_only(c["mu"], c["S"], rt) for rt in c["rts"]]), 1e-5),
    "reforming": Case(
        "steam-reforming equilibrium, 13 temperatures x 2 pressures",
        "SEL minimises Gibbs energy; the reference solves the two reaction extents with "
        "nested brentq on equilibrium constants, a method that only works with few reactions",
        _reforming, _reforming_sel,
        lambda c: np.array([[c["ref"].composition(c["low"], c["high"], T, P) for P in c["run"].PS]
                            for T in c["run"].TS]), 5e-5),
    "skyrmion": Case(
        "energy of the hedgehog Skyrmion (radial profile BVP)",
        "SEL minimises the energy over a Chebyshev profile; the reference is scipy "
        "solve_bvp (tol 1e-8) plus a 400k-point quadrature",
        _solitons, lambda c: [float(once(c, lambda: _sel().load(c["path"])).run("skyrmion").objective)],
        lambda c: [c["ref"].skyrmion_energy()], 1e-7),
    "swarm": Case(
        "8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints)",
        "the example's small instance, the one SLSQP can do; the 24-agent flagship has "
        "no reference",
        _swarm, lambda c: [float(once(c, lambda: _sel().Program(c["src"], data=c["sd"])).run("traj", start={"p": c["sl"]}).objective)],
        lambda c: [c["ref"].slsqp(c["sd"]["P0"], c["sd"]["P1"], c["sl"], c["smin"]).fun], 2e-6),
    "transport": Case(
        "entropic optimal transport, 2200 x 1800 points",
        "SEL's plan selection against log-domain Sinkhorn in numpy (tol 1e-12); stopping "
        "rules differ, and the problem is memory-bound, so a GPU helps SEL most here",
        _transport, _transport_sel,
        _transport_ref, 1e-7),
    "turing": Case(
        "Gray-Scott reaction-diffusion, 128x128, 400 explicit steps",
        "identical arithmetic (explicit Euler, sparse Laplacian); SEL runs it as a scan. "
        "The cleanest measure of what the abstraction costs. SEL keeps evaluated values, "
        "so each WARM repetition builds the program again and pays its tracing",
        _turing, _turing_sel, _turing_ref, 1e-11),
    "flow": Case(
        "2-D Navier-Stokes, two shear layers, 256x256, 500 Runge-Kutta steps (to t = 5)",
        "the same flow, time step and Runge-Kutta scheme by two methods: SEL multiplies by "
        "a 171-mode cosine and sine basis and keeps all 500 steps; numpy uses FFTs and the "
        "flux form and keeps one. The example's own test at t = 5 (1e-3, of time-step "
        "error); its full run is 4,000 steps. SEL keeps evaluated values, so each WARM "
        "repetition builds the program again and pays its tracing",
        _flow, _flow_sel, _flow_ref, 1e-3, kind="caveat", metric="rel"),
    "video": Case(
        "Horn-Schunck optical flow, one frame pair (73,728 unknowns)",
        "the same quadratic; scipy conjugate gradients (rtol 1e-9)",
        _video, _video_sel,
        lambda c: c["ref"].hs_cg(c["Ix"], c["Iy"], c["It"], lam=c["run"].LAM), 1e-3),
    "schmitt": Case(
        "switching waveform of a comparator and a Schmitt trigger",
        "SEL fits each waveform as a whole function (the trigger staged from the plain "
        "one); the reference integrates both with RK45 (rtol 1e-10). Agreement is 0.05 V",
        _schmitt, _schmitt_sel, _schmitt_ref, 0.05, kind="caveat"),
    "denoise": Case(
        "total-variation denoising, 48x48 image",
        "the same objective; scipy L-BFGS-B with a hand-written numpy gradient (ftol 1e-13)",
        _denoise, lambda c: np.asarray(once(c, lambda: _sel().Program(c["src"])).run("tv")["u"]),
        lambda c: c["ref"].scipy_denoise("tv", c["y"], c["D"], c["DT"])[0], 5e-3),
    "ct": Case(
        "CT reconstruction, 48x48: ridge then total variation",
        "the same two objectives; sparse direct solve and L-BFGS-B (ftol 1e-15). Both "
        "sides build their own projection matrix, inside the timing",
        _ct, _ct_sel, _ct_ref, 1e-5),
    "soapfilm": Case(
        "minimal surface over a square, 48x48",
        "SEL minimises area over a spectral basis; the reference minimises finite-"
        "difference area (JAX gradient, scipy L-BFGS-B). Different discretisations, "
        "agreeing to 2e-3 in area; the reference uses JAX too, so it runs where SEL does",
        _soapfilm, lambda c: [float(once(c, lambda: _sel().load(c["path"])).run("area").objective)],
        lambda c: [c["ref"].fd_minimal_surface(c["g"], c["N"])[1]], 2e-3,
        kind="caveat", ref_on="jax"),
    "paths-lp": Case(
        "shortest-path field on a 32x32 grid, as a linear program",
        "the same LP (1024 unknowns, ~4k rows); scipy linprog (HiGHS)",
        _paths, _paths_lp_sel, lambda c: c["ref"].lp(c["c"], c["goal"]), 1e-4),
    "paths-bellman": Case(
        "the same field by value iteration, 96 sweeps",
        "SEL's Bellman recursion against Dijkstra with a heap: an asymptotically better "
        "algorithm, which is the point of showing it. As for turing, each WARM repetition "
        "builds the program again",
        _paths, lambda c: np.asarray(_sel().Program(c["src"], data=c["data"]).eval("bell")),
        lambda c: c["ref"].dijkstra(c["c"], c["goal"]), 1e-9, kind="caveat"),
    "rectifier": Case(
        "half-wave rectifier transient, 801 time points",
        "SEL fits the whole trajectory at once; the reference integrates the stiff ODE "
        "with Radau (rtol 1e-10). Different routes; the example holds them to 5e-3 V",
        _circuit, _circuit_sel, lambda c: c["ref"].rectifier_ivp(c["ts"]), 5e-3, kind="caveat"),
    "fano": Case(
        "broadband matching network: minimax gain over a band",
        "SEL solves the minimax once; the reference restarts Nelder-Mead 60 times, "
        "because one start does not reliably find it. Its time is for all 60",
        _tline, lambda c: [float(once(c, lambda: _sel().Program(c["src"], data=dict(
            om=c["ref"].BAND, c=c["ref"].CLOAD))).run("fano")["s"])],
        lambda c: [c["ref"].minimax_reference()[0]], 1e-5, kind="caveat"),
    "aufbau": Case(
        "screened-atom 2p and 3p energies (radial eigenproblem)",
        "SEL minimises energy for each level over a spectral basis; the reference is a "
        "tridiagonal eigensolve on 12,000 points with Richardson extrapolation",
        _aufbau, _aufbau_sel,
        lambda c: c["ref"].fd_levels(1, 2)[:2], 2e-4, kind="caveat"),
    "maxwell": Case(
        "a dipole's field in 2+1-D spacetime, until half a light-crossing",
        "SEL solves one spacetime least-squares problem over 9,216 Chebyshev "
        "coefficients; the reference is Yee FDTD on 240x240. Different discretisations, "
        "held to 2% (relative L2)",
        _maxwell, _maxwell_sel, _maxwell_ref, 2e-2, kind="caveat", metric="rel"),
    "tsp": Case(
        "travelling salesman, 40 cities: tour length",
        "a heuristic against a heuristic: SEL anneals an elastic net (25 warm-started "
        "solves); the reference is 2-opt with 20 restarts in pure Python. The example "
        "holds the tours within 1% of each other",
        _tsp, _tsp_sel, lambda c: [c["ref"].two_opt(c["C"], restarts=20)[0]], 1e-2,
        kind="caveat", metric="rel"),
    "pendulum": Case(
        "a damped pendulum's swing from 2.4 rad over 20 s",
        "SEL fits the whole motion as a function; the reference steps it with RK45 "
        "(rtol 1e-10). The reference is inline in run.py",
        _pendulum, _pendulum_sel, _pendulum_ref, 1e-3, kind="caveat"),
    "double-well": Case(
        "the two lowest levels of a quantum double well",
        "two constrained minimisations against one tridiagonal eigensolve on 4,000 "
        "points, the natural method in 1-D. The reference is inline in run.py",
        _schrodinger, _schrodinger_sel, _schrodinger_ref, 1e-4, kind="caveat"),
    "trefoil": Case(
        "electrostatic energy of a charged trefoil knot in a box",
        "SEL minimises the variational energy; the reference is a fast sine-transform "
        "Poisson solver on 64^3. Different discretisations, held to 2%",
        _trefoil, lambda c: [float(once(c, lambda: _sel().Program(c["src"])).run("field").objective)],
        _trefoil_ref, 2e-2, kind="caveat", metric="rel"),
    "nurbs": Case(
        "a rational NURBS surface fitted to a calla lily: 126 control coordinates and 42 weights",
        "one nonconvex fit from the same start. SEL runs L-BFGS on its own derivative and "
        "then Newton steps that certify the minimum; the reference is scipy's L-BFGS-B "
        "with a gradient written by hand, and certifies nothing",
        _nurbs, _nurbs_sel, _nurbs_ref, 1e-4),
    "magnet": Case(
        "1,500 steps of a damped pendulum over three magnets, from 25,600 starting points",
        "identical arithmetic: SEL's four recurrences against the same semi-implicit Euler "
        "loop in numpy. SEL keeps every step of the trajectory and runs it once for each of "
        "the two outputs read; the loop keeps the current state",
        _magnet, _magnet_sel, _magnet_ref, 1e-6),
    "thinfilm": Case(
        "the colour of a soap film at 262,144 pixels, from its reflectance at 36 wavelengths",
        "identical formulas, no solve on either side: SEL's definitions against the same "
        "array arithmetic in numpy",
        _thinfilm, _thinfilm_sel, _thinfilm_ref, 1e-9),
    "momentum": Case(
        "500 steps of heavy-ball momentum on the Rosenbrock function",
        "identical arithmetic: SEL's optimiser rule against the same recurrence in a "
        "numpy loop. Two unknowns, so this is SEL's fixed cost",
        _optimizers, _optimizers_sel, _optimizers_ref, 1e-12),
}

# which example each case comes from
EXAMPLE = {"skyrmion": "solitons", "paths-lp": "paths", "paths-bellman": "paths",
           "rectifier": "circuit", "fano": "tline", "double-well": "schrodinger",
           "momentum": "optimizers"}

CLOSED = "the reference is a closed form or a published constant: it does no work comparable to a solve"
CHECKS = "the reference checks SEL's answer (re-measures or replays it) and solves nothing itself"
TRAIN = "a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained"

# every other example, and why it has no fair timing
NOT_COMPARED = {
    "allencahn": "no reference: the checks are symmetry, a refused saddle and the 1-D tanh wall",
    "bec": CHECKS,
    "bilevel": "the reference minimises a closed-form ridge solution; the other two parts are closed forms",
    "catenoid": CLOSED,
    "choreo": CHECKS + " (it integrates Newton's equations from SEL's orbit)",
    "convection": "the onset reference is a collocation eigenproblem solved at the same 42 wavenumbers, and the rolls have no independent solver: they are checked by an identity and published values",
    "codec": "the reference is a different method (PCA, JPEG) on the same image, not the same training problem",
    "color": CLOSED + " (a 4x4 linear solve, valid because the bounds are inactive)",
    "compiled": "not an example: the generated JAX for programs.sel and learning.sel",
    "curves": CLOSED,
    "dicom": "the ct program on a real slice (needs pydicom); the ct row measures the same solver",
    "diffusion": TRAIN,
    "dualcontour": CHECKS,
    "elastica": CLOSED + " (elliptic integrals)",
    "geodesic": "the reference (solve_bvp) starts from SEL's own path, and lensing has several branches",
    "grpo": "stochastic training with no reference",
    "h2plus": CLOSED + " (Wind 1965)",
    "heavyfilm": "the reference solves a different formulation: the sag is given and the load found",
    "helium": CLOSED + " (Pekeris)",
    "hello": "a language model with no reference",
    "hydrogen": CLOSED,
    "kan": TRAIN,
    "merton": CLOSED + "; the Monte Carlo there evaluates a policy, it does not find one",
    "modern": TRAIN,
    "nls3d": "the reference (shooting) starts from SEL's own answer; seeded on its own it may land on another branch",
    "nosecone": CLOSED + " (Newton's 1685 solution)",
    "orbitals": CLOSED,
    "pll": CHECKS + " (it re-runs the loop forward at SEL's settings)",
    "qbounce": CLOSED + " (Airy zeros)",
    "raytrace": "the answer is the known scene that generated the image",
    "router": TRAIN,
    "routes": "the reference discretises differently and starts from a class seed; one route lands in another class",
    "schwarz": CHECKS + " (it triangulates SEL's field and compares with published values)",
    "slowrl": TRAIN,
    "stokes": CLOSED + " (a manufactured solution)",
    "stories": TRAIN + "; the data is downloaded",
    "teapot": "the reference is a deliberately brute-force march on 1,500 of the 172,800 rays: a check, not a rival",
    "transformer": "has its own benchmark against a hand-written JAX twin: transformer/tax.py",
    "tunneling": "the reference is a 40-digit mpmath table: not comparable arithmetic",
    "vortex": CLOSED + " (Burgers-Rott)",
    "wells": "the reference scans a grid for every minimum; SEL makes one local solve per start",
    "wiener": CLOSED + " (Merton, Black-Scholes)",
    "xray": "the answer is the known spectrum the data came from",
    "zoo": "the reference L-BFGS-B is given no gradient, so it differentiates by finite differences: unfair to it",
}
