# Optimizers as programs

An optimizer in SEL is a *step rule*: an ordinary function from
`(x, gradient, state...)` to `(x', state'...)`, handed to any selection on
its strategy line. The whole of momentum:

```math
\min_{p}\ f(p)=(1-p_0)^2+100\,(p_1-p_0^2)^2,\qquad x_{k+1}=x_k-\eta\,(\beta\,m_k+\nabla f(x_k)),\ \ m_{k+1}=\beta\,m_k+\nabla f(x_k)
```

```
mom(x, gr, m) = (x - 0.0015 (0.95 m + gr), 0.95 m + gr)

fit = @[p: [2]] lo(p)
fit via rule(mom) steps 500 start p: p0
```

```
python examples/files/optimizers/run.py          # a few seconds; writes optimizers.png
```

<img src="optimizers.png" width="760" alt="Three step rules racing down the Rosenbrock valley: gradient descent stalls, momentum rings into the optimum, sign-momentum marches partway">

`optimizers.sel` races three rules down the Rosenbrock valley from one
start. Five hundred steps are enough to show each one's character: plain
gradient descent zigzags into the valley floor and crawls; momentum sloshes
up the far wall, then rings its way into the optimum (loss 7e-10);
sign-momentum (a Muon-flavoured update — the step direction is a nonlinear
function of the momentum) marches at constant speed and covers most of the
valley.

The trajectories are the same updates written as **explicit-range
recurrences** (`xm[k: 0..500] = ...`), which doubles as the check: the rule
machinery and the hand-written recurrence land on the same point to 1e-14,
and both match a plain numpy loop. For the real Muon — Newton–Schulz
orthogonalisation of a momentum *matrix*, as a rule — see
`tests/test_rule.py`.
