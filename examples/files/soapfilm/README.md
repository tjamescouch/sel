# A nonlinear PDE in three lines: the soap film

`soapfilm.sel` finds the surface of least area whose boundary is pinned to a
wavy wire frame — the minimal-surface equation. The entire problem:

```math
\min_{v}\ \int_0^1\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = g + x(1-x)\,y(1-y)\,v(x,y)
```

```
area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
area via lbfgs(100) >> newton disc v: cheb(14, 12)
```

```
python examples/files/soapfilm/run.py          # about 10 s on a laptop CPU; writes soapfilm.png
```

<img src="soapfilm.png" width="640" alt="The minimal surface pinned to a wavy wire frame">


Three things worth noticing:

* **The unknown is a function of two variables.** `v: (R, R) -> R` is
  discretised as a 14x12 tensor-product Chebyshev surface; `dx`/`dy` are
  partial derivatives (they nest: `dx(dx(u))`), and the objective is a real
  2-D integral.
* **The boundary condition costs nothing.** The bubble factor
  `x (1 - x) y (1 - y)` vanishes on the edges of the square, so `u = g`
  there exactly, by construction — no constraints, no penalty terms.
* **A short start, then Newton.** L-BFGS alone spends its whole budget of
  5000 steps almost stationary here, so whether it passes the gradient test
  is luck. A hundred steps reach Newton's basin, and Newton ends at a
  gradient of 1e-10 in about six more. That still holds for a taller wire
  (`a = 0.6`).
* **The check is independent.** `run.py` also minimises the *discrete* area
  on a 48x48 grid (scipy L-BFGS with exact gradients) and compares: the two
  areas agree to ~1e-4, and the pointwise gap concentrates in the one grid
  strip where the finite-difference grid under-resolves the wavy edge.

For a linear PDE with an exact answer, see `tests/test_pde.py`: Poisson on
the unit square solves in **one Newton step** (the residual is linear in v,
so the squared-residual objective is quadratic) and matches
`sin(pi x) sin(pi y)` to 2e-4 with an 8x8 surface.


## The pringle

Same principle, a different wire ([`pringle.sel`](pringle.sel)): all four
edges sculpted -- two arch up, two dip -- and the film settles into a
hyperbolic-paraboloid vault, first try, no start seed.

<img src="pringle.png" width="620" alt="The pringle: a hyperbolic-paraboloid minimal surface pinned to a four-edge sculpted wire, SEL area 1.679284 vs finite differences 1.679210">

Checked the same way (`tests/test_soapfilm.py`): the independent
finite-difference minimisation agrees on the area to 7e-5 and pointwise
to 1.3e-4, the boundary is exact by construction, and the centre sits
between the dipped and arched edges. Contributed from a live sellab
run.
