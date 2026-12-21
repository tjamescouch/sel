"""Certification fuzzer for SEL.

The rule tested: if SEL says a point is certified, then no feasible point near
it has a lower objective. The oracle samples feasible points around the claimed
answer and evaluates the same objective in numpy, so it needs no known answer.

Shapes generated (the ones that have broken certification before):
  poly1   1-D polynomials, degree 3-6, often with a box: inflections, flat
          minima, maxima sitting on a bound
  quad2   2-D indefinite quadratics plus a quartic, in a box or on a simplex:
          saddles, concave corners, bounds with no multiplier
  bilin   bilinear objectives x[0]*x[1] with linear constraints
  scaled  any of the above with the objective multiplied by 10^k (k in -12..12)
          and/or the variable in other units: x = s*u, s in 1e-4..1e4
  pad     any of the above plus constraints that are never active

Usage: python certfuzz.py FIRST_SEED N [family ...]
Prints one JSON line per case. "WRONG" = certified, yet a lower feasible point
sits next to it. Statuses starting "refused" are not failures.
"""
import json
import re
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from sel import Program  # noqa: E402


def fmt(c):
    return repr(float(c))


# ---------------------------------------------------------------- problems
def poly1(rng):
    deg = int(rng.integers(3, 7))
    roots = rng.uniform(-2, 2, size=deg - 1)
    # derivative with chosen stationary points, sometimes repeated (flat)
    if rng.random() < 0.4:
        roots[1] = roots[0]
    dc = np.poly(roots) * rng.choice([-1, 1])
    c = np.polyint(dc)
    terms = [f"{fmt(c[i])}*x[0]^{deg - i}" for i in range(deg)]
    expr = " + ".join(terms)
    f = lambda x, c=c: float(np.polyval(c, x[0]))
    cons = []
    if rng.random() < 0.7:
        lo, hi = sorted(rng.uniform(-2.5, 2.5, size=2))
        cons = [(0, ">=", lo), (0, "<=", hi)]
    return dict(n=1, expr=expr, f=f, cons=cons, lin=[])


def quad2(rng):
    Q = rng.normal(size=(2, 2)); Q = Q + Q.T
    b = rng.normal(size=2)
    q4 = rng.choice([0.0, abs(rng.normal()) * 0.1])
    expr = (f"{fmt(Q[0,0]/2)}*x[0]^2 + {fmt(Q[1,1]/2)}*x[1]^2 + {fmt(Q[0,1])}*x[0]*x[1]"
            f" + {fmt(b[0])}*x[0] + {fmt(b[1])}*x[1] + {fmt(q4)}*(x[0]^4 + x[1]^4)")
    f = lambda x, Q=Q, b=b, q4=q4: float(0.5 * x @ Q @ x + b @ x + q4 * np.sum(x ** 4))
    r = rng.random()
    if r < 0.45:
        cons = [(i, op, v) for i in range(2) for op, v in ((">=", -1.0), ("<=", 1.0))]
        lin = []
    elif r < 0.8:
        cons = [(0, ">=", 0.0), (1, ">=", 0.0)]
        lin = [([1.0, 1.0], "<=", 2.0)]
    else:
        cons, lin = [(0, ">=", 0.0), (1, ">=", 0.0)], []
        if q4 == 0:   # keep it bounded below
            expr += " + 0.05*(x[0]^4 + x[1]^4)"
            f0 = f
            f = lambda x, f0=f0: f0(x) + 0.05 * float(np.sum(x ** 4))
    return dict(n=2, expr=expr, f=f, cons=cons, lin=lin)


def bilin(rng):
    a = rng.uniform(0.5, 2)
    s = rng.choice([-1.0, 1.0])
    c1 = rng.normal() * 0.1
    expr = f"{fmt(s)}*x[0]*x[1] + {fmt(c1)}*x[0]"
    f = lambda x, s=s, c1=c1: float(s * x[0] * x[1] + c1 * x[0])
    cons = [(0, ">=", 0.0), (1, ">=", 0.0), (0, "<=", 3.0), (1, "<=", 3.0)]
    lin = [([1.0, 1.0], "<=", 2 * a)]
    return dict(n=2, expr=expr, f=f, cons=cons, lin=lin)


BASE = {"poly1": poly1, "quad2": quad2, "bilin": bilin}


def scaled(rng):
    p = BASE[rng.choice(list(BASE))](rng)
    k = float(10.0 ** rng.integers(-12, 13))
    s = float(10.0 ** rng.integers(-4, 5)) if rng.random() < 0.5 else 1.0
    # x = s*u: rewrite x[i] as (s*u[i]), constraints divide by s
    expr = re.sub(r"x\[(\d+)\]", lambda m: f"({fmt(s)}*u[{m.group(1)}])", p["expr"])
    expr = f"{fmt(k)}*({expr})"
    f0 = p["f"]
    f = lambda u, f0=f0, s=s, k=k: k * f0(s * np.asarray(u))
    cons = [(i, op, v / s) for i, op, v in p["cons"]]
    lin = [(w, op, v / s) for w, op, v in p["lin"]]
    return dict(n=p["n"], expr=expr.replace("u[", "x["), f=f, cons=cons, lin=lin, unit=1.0 / s,
                tag=f"k=1e{int(np.log10(k))} s=1e{int(np.log10(s))}")


def pad(rng):
    p = BASE[rng.choice(list(BASE))](rng)
    p["lin"] = p["lin"] + [([1.0] * p["n"], "<=", 50.0)]
    p["cons"] = p["cons"] + [(0, ">=", -40.0)]
    return p


FAMILIES = {**BASE, "scaled": scaled, "pad": pad}


# ---------------------------------------------------------------- the oracle
def feasible(p, x, tol):
    for i, op, v in p["cons"]:
        if (op == ">=" and x[i] < v - tol) or (op == "<=" and x[i] > v + tol):
            return False
    for w, _op, v in p["lin"]:
        if np.dot(w, x) > v + tol:
            return False
    return True


def refute(p, x, rng, samples=400):
    """A feasible point near x with a clearly lower objective, or None.

    Independent of sel's own probe on purpose: random and axis directions at
    radii 1e-2..1e-5 of max(|x|, the problem's unit), judged against the
    objective's variation over all samples.
    """
    x = np.asarray(x, float)
    fx = p["f"](x)
    base = max(p.get("unit", 1.0), float(np.max(np.abs(x))))
    steps = []
    for r in (1e-2, 1e-3, 1e-4, 1e-5):
        for _ in range(samples // 4):
            d = rng.normal(size=x.size)
            steps.append(r * base * d / np.linalg.norm(d))
        for i in range(x.size):             # the axes reach the faces of a box
            for sgn in (1.0, -1.0):
                d = np.zeros(x.size); d[i] = sgn * r * base
                steps.append(d)
    pts = [x + d for d in steps if feasible(p, x + d, 0.0)]
    if not pts:
        return None
    vals = np.array([p["f"](y) for y in pts])
    spread = float(np.max(vals) - min(vals.min(), fx))
    j = int(np.argmin(vals))
    drop = fx - vals[j]
    if drop > 1e-6 * spread and drop > 1e-13 * abs(fx):
        return pts[j], vals[j], fx
    return None


def source(p):
    st = [f"x[{i}] {op} {fmt(v)}" for i, op, v in p["cons"]]
    st += [" + ".join(f"{fmt(w)}*x[{i}]" for i, w in enumerate(ws)) + f" {op} {fmt(v)}"
           for ws, op, v in p["lin"]]
    tail = (" st " + ", ".join(st)) if st else ""
    return f"f = @[x: [{p['n']}]] {p['expr']}{tail}"


def run(seed, family):
    rng = np.random.default_rng(seed)
    p = FAMILIES[family](rng)
    src = source(p)
    t = time.time()
    try:
        w = Program(src).run("f")
    except Exception as e:
        return dict(seed=seed, family=family, status="error", err=f"{type(e).__name__}: {str(e)[:160]}", src=src)
    x = np.atleast_1d(np.asarray(w["x"], float))
    out = dict(seed=seed, family=family, src=src, tag=p.get("tag", ""), certified=bool(w.certified),
               x=x.tolist(), obj=float(p["f"](x)), curvature=str(w.curvature), reason=str(w.reason),
               secs=round(time.time() - t, 1))
    if not feasible(p, x, 1e-6 * (1 + np.max(np.abs(x)))):
        out["status"] = "WRONG: infeasible" if w.certified else "refused, infeasible"
        return out
    bad = refute(p, x, np.random.default_rng(seed + 10**6))
    if bad is None:
        out["status"] = "ok" if w.certified else "refused (point is a local min)"
    else:
        y, fy, fx = bad
        out["status"] = "WRONG" if w.certified else "refused, rightly"
        out["lower"] = dict(at=np.asarray(y).tolist(), f=fy, drop=fx - fy)
    return out


if __name__ == "__main__":
    first, n = int(sys.argv[1]), int(sys.argv[2])
    fams = sys.argv[3:] or list(FAMILIES)
    for s in range(first, first + n):
        for fam in fams:
            print(json.dumps(run(s, fam)), flush=True)
