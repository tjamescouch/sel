# Merton's problem three ways

One stochastic control problem -- how much of your wealth to risk and how
much to consume, continuously, under a Wiener process -- solved by two
selections that share no code, no discretisation, and no solver, then
checked against the closed form. The verification theorem of stochastic
control says the three must agree. They do, and the agreement is the
check: path-space optimisation, dynamic programming, and analysis are the
same fact written three ways.

```math
\begin{aligned}
\min_{h,p,q}\ &\int_0^1\int_{-0.7}^{0.7}\Big(R_{\mathrm{HJB}}^2 + R_{\mathrm{FOC}}^2 + R_{\mathrm{env}}^2\Big)\,dx\,dt + 10\int_{-0.7}^{0.7}\big(h(1,x) - e^{-\rho}\big)^2\,dx \\
R_{\mathrm{HJB}}&=-h_t+\big(r+p\,(\mu-r)-e^{q}\big)\,g+\tfrac12\sigma^2p^2d_2-e^{-\rho t-q} \\
R_{\mathrm{FOC}}&=(\mu-r)\,g+p\,\sigma^2d_2,\qquad R_{\mathrm{env}}=g-e^{-\rho t-2q} \\
g&=h-h_x,\qquad d_2=-2h+3h_x-h_{xx}
\end{aligned}
```

```
python examples/files/merton/run.py            # about 2 minutes; writes merton.png
```

<img src="merton.png" width="860" alt="Wealth fan under the learned policy, the allocation and consumption rate from paths and HJB against the closed form, and the value function">

* **`policy.sel` -- the problem as lived.** The unknowns are a whole
  policy: allocation `p(t, m)` and log consumption rate `q(t, m)`, two
  Chebyshev surfaces over time and squashed log wealth (`m = tanh(log W)`
  keeps the state inside the basis's square). Wealth follows
  Euler-Maruyama *in log space* -- positive by construction -- and the
  selection maximises expected discounted CRRA utility over 4,096
  reparameterised paths. L-BFGS converges with a strict-local-maximum
  certificate. Checked where it counts: on fresh paths of the same
  discrete market, the learned policy's value matches the closed-form
  policy's to 7e-4 -- and *beats* it, slightly and legitimately, because
  it is tuned to the discrete-time game while the closed form is the
  continuous-time optimum (that gap, ~0.03 at dt = 1/16, is pure time
  discretisation). On the region the paths actually visit, the learned
  allocation sits within 0.18 of the Merton fraction and consumption
  within 3% of `W/f(t)`; off the visited tube the objective carries no
  information and the policy is honestly unidentified.
* **`hjb.sel` -- the problem as an equation.** The same problem by
  dynamic programming: the Hamilton-Jacobi-Bellman equation as a
  least-squares system in scale-free variables (`x = log W`,
  `V = -h(t, x) e^-x`). Three function unknowns -- the value surface and
  both controls -- tied together by the PDE, the two first-order
  optimality conditions, and the terminal condition, all inside one
  `int[t, x]`. Solved in two staged runs: adam from the terminal
  condition (the one piece of the solution the problem statement hands
  you), then a newton polish that converges with a positive-definite
  Hessian and residual 4e-10. The recovered allocation is the Merton
  fraction to 5e-5, consumption to 4e-5 relative, the value surface to
  1e-5 -- none of which the program was told.
* **`reference.py` -- the problem as analysis.** The closed form
  (constant allocation `(mu-r)/(gamma sigma^2)`, consumption `W/f(t)`
  with `f' = nu f - 1`) plus a scipy ODE integration of `f`'s equation,
  so the formula is itself checked rather than trusted; and the plain
  numpy simulator of the discrete market in which the two sel routes are
  compared head-to-head.

Two honest notes. The landscape of the joint HJB system is genuinely
multimodal: started cold, both L-BFGS and newton certify *spurious*
strict local minima, which is why the staging (terminal-condition start,
adam, then newton) is part of the program, not a tuning detail. And the
two-stage handoff uses `w["h"].coefficients` -- a solved function
variable hands its basis coefficients to the next run's `start`.
