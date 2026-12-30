# Stokes flow: a constraint on a continuum

`stokes.sel` finds the velocity field of slowest viscous dissipation that is
exactly incompressible — Stokes flow — with the physics written as it is
said: minimise the dissipation, subject to `div(u) = 0` *everywhere*.

```math
\begin{aligned}
\min_{v}\ &\int_0^1\int_0^1\Big(\tfrac12\,\lVert\nabla u\rVert^2 - f\cdot u\Big)\,dx\,dy\quad\text{s.t.}\quad \nabla\cdot u = 0 \\
&u(x,y)=x(1-x)\,y(1-y)\,v(x,y),\quad\text{so}\quad u=0\text{ on the walls}
\end{aligned}
```

```
stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1] (0.5 |grad u|^2 - f . u)
  st div(u)(x, y) = 0
stokes via newton disc v: cheb(14, 12)
```

```
python examples/files/stokes/run.py          # about 10 s; writes stokes.png
```

<img src="stokes.png" width="680" alt="Streamlines of the solved Stokes flow: two counter-rotating vortices, colored by speed">

Three things worth noticing:

* **The unknown is a vector field.** `v: (R, R) -> R[2]` is one Chebyshev
  surface per component; the boundary clamp is the bubble factor
  `xi(x) xi(y)`, costing nothing.
* **The constraint has free continuous variables.** `st div(u)(x, y) = 0`
  with `x`, `y` bound nowhere means *for all x, y*: it is enforced at Gauss
  collocation points (one per Chebyshev coefficient per axis) through the
  same augmented Lagrangian as any other constraint.
* **Nothing is derived by hand.** The problem is manufactured from a
  streamfunction `psi*` written in the program; the exact field is
  `(dy(psi), -dx(psi))` and the body force `-lap(u*)` — all by the gradient
  binder. `run.py` checks the solved field against the closed form on a
  48x48 grid (agreement ~2e-9).
