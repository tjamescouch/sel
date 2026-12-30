# Self-similar blow-up as an eigenvalue selection

Three discrete self-similar modes (`mode0`, `mode1`, `mode2`) of the nonlinear
PDE $u_t = u_{xx} + u^3$ solved **jointly** for both the spatial profile $F(y)$
and the blow-up eigenvalue $\lambda$ (`@[v: R -> R, lam: R]`) in `blowup.sel`.

```math
\begin{aligned}
\min_{v,\,\lambda}\ &\int_0^{L}\big(F''(y)-\tfrac{y}{2}F'(y)-\lambda F(y)+F(y)^3\big)^2\,dy,\qquad F(y)=\big(1-\tfrac{y^2}{L^2}\big)\big(1.2+y^2v(y)\big),\ \text{so }F(0)=1.2,\ F(L)=0 \\
&\text{three branches:}\quad F(2.5)\le-0.5,\qquad0.2\le\lambda\le1.6,\qquad\lambda\ge1.8
\end{aligned}
```

```
python examples/files/blowup/run.py               # three modes (~17 s), then the ladder (~6 min); both pngs
python examples/files/blowup/run.py --no-ladder   # just the three modes + blowup.png
```

<img src="blowup.png" width="900" alt="Three discrete self-similar blow-up modes and eigenvalues, physical finite-time collapse, and space-time singularity cone">

**Everything is checked.** Each discovered eigenvalue $\lambda_k$ and full
profile $F_k(y)$ matches an independent SciPy RK45 shooting solve: `mode1` to
`7e-13` in $\lambda$, `mode2` to `4e-10`, and `mode0` to `2e-6`.

## The ladder: one sweep finds the whole family

The three modes above each need a hand-written bound and a tuned start.
There is a strategy that needs neither: hold $\lambda$ fixed as **data**
and the mode hunt becomes a 1-D landscape --
$\min_v \mathrm{res}(v, \lambda)$ dips toward zero exactly at the
eigenvalues. `run.py` sweeps `lam0` across $[-40, 30]$ in steps of $0.5$
(`p.sweep("scan", lam0=...)`, a cold start at every value), then polishes
each dip with the joint selection `polish` -- $v$ and $\lambda$ free
together -- seeded from the dip's own sweep solution.

<img src="blowup_ladder.png" width="1000" alt="Top: the sweep objective over lambda with seven dips at the seven small-amplitude eigenvalues and three dashed eigenvalues leaving no dip. Bottom: the seven polished profiles over the RK45 shooting profiles.">

**What is checked.** Independent RK45 shooting (`reference.all_modes`)
finds exactly ten eigenvalues in $[-40, 40]$. The sweep's seven dips
polish into seven of them: every $|\Delta\lambda| \le 3\times10^{-7}$
(five of them $\le 2\times10^{-10}$), every profile matching shooting to
$10^{-6}$. A polished dip only counts when the witness's **equation
verdict** reads `satisfied`, not merely `converged` -- a stationary point
at nonzero residual reports `NOT satisfied (best fit only)`. The three
large-amplitude modes ($\lambda$ = 7.38, 15.75, 27.49) leave no dip and
are not found cold; the checks assert the misses as well as the hits.
`tests/test_blowup.py` pins the inner window of the same recipe.
