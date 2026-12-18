# Bilevel: differentiating through a solver

Three programs whose outer selection differentiates *through* an inner one by
the implicit function theorem. Each has a closed form, and each compiles to
standalone JAX that matches the interpreter to the bit.

| Program | Inner selection | Closed form checked |
| --- | --- | --- |
| `oscillator.sel` | the initial velocity that best explains the trajectory | damping 0.4, stiffness 2.5, residual 0 (noiseless data) |
| `hypertune.sel` | ridge regression at penalty `l` | `w*(l) = (X'X + lI)^-1 X'y`; the tuned `l` matches a scipy scalar search |
| `imaml.sel` | proximal adaptation `argmin_p ||p - a||^2 + mu ||p - th||^2` | `th* = ((1+mu) mean(b) - mean(a)) / mu` |

The oscillator's plant is a coupled recurrence — two sequences updated
together — which compiles to a single `lax.scan`; the inner argmin compiles
to a Newton solve differentiable via `jax.lax.custom_root`.

```math
\min_{\lambda\ge 0}\ \big\|y_{\mathrm{va}}-X_{\mathrm{va}}\,w^*(\lambda)\big\|^2,\qquad w^*(\lambda)=\arg\min_{w}\ \|y_{\mathrm{tr}}-X_{\mathrm{tr}}\,w\|^2+\lambda\|w\|^2
```

```
python examples/files/bilevel/run.py           # writes bilevel.png
```

solves every program in the interpreter, checks the closed forms with plain
numpy/scipy, compiles each file with `--strict`, and asserts that the
compiled answers agree with the interpreter past 1e-12.

<img src="bilevel.png" width="760" alt="Validation loss over the ridge penalty, with the optimum found by differentiating through the inner solve and scipy's scalar search landing on the same point">

