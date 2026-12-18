# Finite-horizon LQR: optimal control as one argmin

A double integrator -- position, velocity, controllable acceleration --
must reach the origin while paying for state error and control effort.
The whole optimal-control problem is one selection over the control
sequence; the state trajectory is the recurrence, so every candidate `u`
is dynamically feasible by construction (single shooting):

```math
\min_{u}\ \sum_{t=0}^{H-1}\big(x_{t+1}^{ \top}Q\,x_{t+1}+u_t^{ \top}R\,u_t\big)+x_H^{ \top}Q_f\,x_H\quad\text{s.t.}\quad x_{t+1}=A\,x_t+B\,u_t,\ x_0\ \text{given}
```

```sel
lqr = @[u: [H, 1]]
  (+[t] (x[t+1] . (Q x[t+1]) + u[t] . (R u[t]))) + x[H] . (Qf x[H])
  where x[t: 0..H] = A x[t-1] + B u[t-1], x[0] = x0

lqr via newton
```

<img src="lqr.png" width="800" alt="The argmin's trajectory settles to the origin; its control sequence lies exactly on the Riccati dynamic-programming solution">

The classic route to this problem is the backward Riccati recursion --
dynamic programming over the cost-to-go. `reference.py` runs it
independently and closes the loop on the resulting time-varying gains.
The two routes could hardly look less alike (one argmin over 40 numbers
vs a backward matrix recursion plus a forward rollout), and they must
land on the same answer.

Checks (`reference.py`, `tests/test_lqr.py`):

* The argmin's controls match the Riccati rollout to 8.7e-14; the
  trajectories match to 1.1e-14; the objectives to 2.8e-14.
* The objective is a strictly convex quadratic in `u`, so newton's first
  step solves it: converged in 2 iterations, and the witness certifies a
  positive-definite Hessian at the solution.
* The controller regulates: from `x0 = (1, 0)` the terminal state is
  `(-2.3e-6, 4.8e-3)`, objective 69.217902, first control -3.791129.

Convention note: the stage cost reads the successor state `x[t+1]` (the
states the controls can influence), which is also what lets the offsets
infer every index range. The textbook form that also counts the fixed
`x[0]` differs by the constant `x0' Q x0` and has the same argmin.

The MPC sketch in [the guide](../../../GUIDE.md) is this same single-shooting
shape; from here the natural steps are constraints on `u` (clipped
actuators), nonlinear dynamics in the recurrence, and differentiating
through the inner solve to tune a controller -- `examples/files/merton` shows
that last pattern on a control problem solved three ways.
