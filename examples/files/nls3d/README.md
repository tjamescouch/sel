# nls3d — 3D supercritical NLS self-similar collapse

The spherically symmetric cubic Nonlinear Schrödinger equation
`i psi_t + lap psi + |psi|^2 psi = 0` is supercritical in 3D: solutions
collapse in finite time, and near the singularity they take the self-similar
form

```math
\begin{aligned}
\min_{f,\,g,\,A,\,b}\ &\int_{0.05}^{L}y^2\,\Big|U''+\tfrac{2}{y}U'-U+|U|^2U+i\,b\,(U+y\,U')\Big|^2dy+10\,\Big[\big(L\,u'+u-\tfrac wb\big)^2+\big(L\,w'+w+\tfrac ub\big)^2\Big]_{y=L} \\
&U=u+iw,\qquad u=\frac{A}{1+y^2/4}+\frac{y^2}{L^2}f(y),\qquad w=\frac{y^2}{L^2}g(y)
\end{aligned}
```

    psi(r, t) = (2b(T - t))^(-1/2 - i/(2b)) Q(r / sqrt(2b(T - t)))

The complex profile `Q(y) = u(y) + i w(y)` satisfies

    Q'' + (2/y) Q' - Q + i b (Q + y Q') + |Q|^2 Q = 0

with `Q'(0) = 0`, `Im Q(0) = 0`, and the outgoing radiation condition
`L Q'(L) + (1 + i/b) Q(L) = 0` at the window edge. Neither the peak amplitude
`A = Q(0)` nor the collapse rate `b` has a closed form: both are nonlinear
eigenvalues, fixed only by the boundary behaviour.

`nls3d.sel` is one selection over four unknowns — two real Chebyshev
functions `(f, g)` carrying the profile with its origin behaviour built in
(`u = A / (1 + y^2/4) + (y/L)^2 f`, `w = (y/L)^2 g`), and the two scalars
`(A, b)` — minimising the squared ODE residual plus the radiation penalty. Different
starting points discover different branches:

| branch | L | start (A0, b0) | found (A, b) | shooting agreement |
| --- | --- | --- | --- | --- |
| ground `Q_{1,0}` | 10 | (1.88, 0.92) | (1.8859400, 0.9177809) | 3.7e-3 / 2.2e-3 |
| excited | 12 | (0.85, 0.33) | (0.8300286, 0.3141721) | 2.8e-5 / 7.0e-6 |
| multi-oscillation | 12 | (1.00, 0.25) | (0.9173498, 0.2122932) | 2.8e-8 / 2.2e-8 |

The low branches run plain `newton` from their starts. The multi-oscillation
branch runs `lbfgs >> newton` (`nls3d_far` in the program): from any nearby
start, newton's early steps on this residual are platform-sensitive enough to
fall into the ground state's basin on some machines; lbfgs walks the residual
down stably first, and newton certifies where it lands.

Checks (`reference.py`, `tests/test_nls3d.py`): each branch is confirmed by
independent SciPy RK45 shooting — integrate the real ODE system from a series
start at the origin and root-find `(A, b)` on the two radiation residuals at
`L`. Refined from the SEL answer, the root barely moves, and the whole
profile `Q(y)` agrees (max deviation 3.7e-3 / 4.2e-5 / 2.1e-6 per branch —
the ground branch's gap is the `L = 10` window truncating its slow tail).

    python examples/files/nls3d/run.py        # solves all three, checks, writes nls3d.png

![nls3d](nls3d.png)
