# The efficient frontier as a family of argmins

`frontier.sel` is Markowitz portfolio selection stated as what it is: a
constrained argmin per mandate. The unknown is the weight vector, the
objective is portfolio variance, and the constraints say the rest --
fully invested, hit the target return, and (for the long-only mandate)
no shorts, written as the bound `@[w: [N] >= 0]`.

```math
\min_{w}\ w^{ \top}\Sigma\,w\quad\text{s.t.}\quad\textstyle\sum_i w_i=1,\ \ w^{ \top}\mu=r_t\qquad\qquad\max_{w}\ \frac{w^{ \top}\mu-r_f}{\sqrt{w^{ \top}\Sigma\,w}}\quad\text{s.t.}\quad\textstyle\sum_i w_i=1
```

```
port = @[w: [N]] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
```

The target return `rt` is data, so `run.py` traces the whole frontier with
one sweep -- `p.sweep("port", rt=[...])` solves a fresh program per target
-- and the tangency portfolio is a one-line argmax of the Sharpe ratio.

```
python examples/files/frontier/run.py            # a few seconds; writes frontier.png
```

<img src="frontier.png" width="860" alt="The efficient frontier, long-only frontier, capital market line and tangency portfolio; and the long-only weight transition map">

The market is synthetic -- eight assets, ten years of daily returns from a
three-factor model, moments estimated from the sample the way a desk would
-- so every solved portfolio can be checked against the closed forms:

* **Each swept portfolio solves its KKT system.** The equality-constrained
  QP has an exact solution by linear algebra; the sel weights match it to
  ~1e-7 at every target.
* **The frontier is the two-fund theorem's quadratic.** Along the swept
  frontier, variance as a function of target return matches
  (A r^2 - 2 B r + C) / (A C - B^2) to ~1e-10.
* **The tangency portfolio is S^-1 (mu - rf).** The argmax of the Sharpe
  ratio lands on the closed form to ~1e-7, and the capital market line
  through it touches the frontier at exactly that point.
* **The long-only mandate agrees with an independent solver.** scipy's
  SLSQP, started feasible, finds the same weights to ~1e-6 -- and the
  long-only frontier sits inside the unconstrained one exactly where the
  mandate binds (the transition map shows the shorts it had to give up).

Two solver behaviours this example exercises: simple bounds pass through
the augmented Lagrangian to L-BFGS-B, which enforces them by projection
and judges convergence by the projected gradient (the one that vanishes at
an active bound); and the final witness comes from a polish solve under
the converged multipliers at mild penalty, so "converged" means KKT
stationarity, not an artifact of penalty stiffness. Returns are in decimal
units (0.08, not 8%) to keep the objective O(1) -- the scale the solver's
relative tolerances are written for.
