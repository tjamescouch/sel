# Self-similar blow-up as an eigenvalue selection

Three discrete self-similar modes (`mode0`, `mode1`, `mode2`) of the nonlinear
PDE $u_t = u_{xx} + u^3$ solved **jointly** for both the spatial profile $F(y)$
and the blow-up eigenvalue $\lambda$ (`@[v: R -> R, lam: R]`) in `blowup.sel`.

$$
\min_{F,\,\lambda}\ \int_0^{L}\big(F''(y)-\tfrac{y}{2}F'(y)-\lambda F(y)+F(y)^3\big)^2\,dy\qquad\text{(three branches, selected by constraints on }\lambda\text{ and }F\text{)}
$$

```
python examples/blowup/run.py          # ~6 s; writes blowup.png
```

<img src="blowup.png" width="900" alt="Three discrete self-similar blow-up modes and eigenvalues, physical finite-time collapse, and space-time singularity cone">

**Everything is checked.** Each discovered eigenvalue $\lambda_k$ and full
profile $F_k(y)$ matches an independent SciPy RK45 shooting solve: `mode1` to
`7e-13` in $\lambda$, `mode2` to `4e-10`, and `mode0` to `2e-6`.
