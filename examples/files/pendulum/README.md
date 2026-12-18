# The damped pendulum, solved as a selection

`pendulum.sel` states the whole problem: choose the motion minimising the
squared residual of `th'' + c th' + sin(th) = 0` from a given initial angle,
at rest, as a Chebyshev series:

```math
\min_{\theta}\ \int_0^{20}\big(\theta''(t) + c\,\theta'(t) + \sin\theta(t)\big)^2\,dt,\qquad \theta(0)=\theta_0,\ \ \theta'(0)=0
```

```
swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2
          st  th(0) = th0,  th'(0) = 0
swing via lsq disc th: cheb(48)
```

```
python examples/files/pendulum/run.py          # about 30 s; writes pendulum.png
```

<img src="pendulum.png" width="720" alt="Phase portrait: four trajectories spiralling into the stable equilibrium over the vector field, with RK45 dots on every curve">


`run.py` solves it from four initial angles and draws the phase portrait:
the vector field as streamlines, the four solutions spiralling into the
stable equilibrium (the one launched from 3.0 rad hugs the separatrix past
the inverted saddle before falling in), and an RK45 integration as black
dots sitting on every curve. Solving an ODE by *minimising its residual*
with Newton is not a numerically gentle method -- matching RK45 to between
1e-7 and 1e-5 across all four trajectories, nonlinearity included, is the
point of the demo. `tests/test_pendulum.py` checks the hardest launch.
