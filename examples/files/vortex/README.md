# The 3D Navier-Stokes vortex family

Three regimes of an exact 3D incompressible Navier-Stokes flow — the
**Burgers-Rott stretched vortex** — solved in `vortex.sel` and rendered as
inward-spiraling, axially-stretching 3D streamlines.

```math
\begin{aligned}
\min_{v}\ &\int_{0.02}^{1}\Big(\tfrac{\gamma}{2}\,r\,\Gamma'(r)+\nu\big(\Gamma''(r)-\tfrac{\Gamma'(r)}{r}\big)\Big)^2dr\qquad\text{(Burgers--Rott: strain against diffusion)} \\
&\Gamma(r)=r^2+r(1-r)\,v(r),\quad\text{so}\quad\Gamma(0)=0,\ \Gamma(1)=1
\end{aligned}
```

```
python examples/files/vortex/run.py          # ~10 s; writes vortex.png
```

<img src="vortex.png" width="900" alt="Three 3D Navier-Stokes vortex regimes showing inward-spiraling, axially-stretching streamlines colored from teal (slow outer rotation) to orange (fast inner core)">

Fluid is drawn radially inward ($u_r = -\frac{\gamma}{2} r$) and stretched
upward and downward along the spin axis ($u_z = \gamma z$), conserving angular
momentum until viscosity $\nu$ halts the core collapse. Lowering $\nu$
concentrates the rotation into a tighter, faster orange core.

**Everything is checked.** Each solved circulation profile $g(r) = r u_\theta(r)$
matches the exact Navier-Stokes closed form
$g^*(r) = (1 - e^{-\gamma r^2 / (4\nu)}) / (1 - e^{-\gamma / (4\nu)})$
to `2e-13` (`viscous`), `6e-9` (`balanced`), and `3e-5` (`stretched`).
