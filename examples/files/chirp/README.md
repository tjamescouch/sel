# What the residuals say the model left out

A ringing signal that dies away. It has two modes, and the first model has
one:

```math
\min_{a,b,d,\omega}\ \sum_i \Big(y_i - e^{-d\,t_i}\big(a\cos\omega t_i + b\sin\omega t_i\big)\Big)^2
```

```sel
one = @[a: R, b: R, d: R, w: R] +[i] (y[i] - mode(a, b, d, w)[i])^2
one via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5
```

```
python examples/files/chirp/run.py          # a few seconds; writes chirp.png
```

<img src="chirp.png" width="860" alt="Left: one mode misses the shoulders of the signal and leaves a clear 5.1 rad/s wave behind. Right: two modes follow it, leaving a small even ripple at 17 rad/s">

The one-mode fit converges and is certified: it is the best *one-mode* fit.
Whether one mode is enough is a different question, and
`w.problem.residuals()` answers it. It returns `y - fit` as the objective
defines it, and here that is not noise but a wave, strongest at 5.1 rad/s.

`two` adds a mode starting near there. What is left drops from 0.167 to
0.028, which is the size of the ripple the signal was built with
(0.04 / √2), and its strongest frequency is the ripple's own 17 rad/s.

**What is checked.** Both fits match scipy's `least_squares` to 1e-6, in
every parameter and every residual. The two frequencies left behind come from
a plain Fourier scan, and have to be the second mode's and the ripple's.
