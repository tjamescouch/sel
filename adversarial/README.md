# Adversarial programs

34 small programs written to break a solver: ill-conditioned, infeasible,
unbounded, started on a saddle or a maximum, overflowing, scaled over thirteen
decades. Each says what must be true of it in `-- expect` comments, in the
conformance suite's format. Where sel cannot solve one, the expectation is
that it **says so**: a wrong claim is the failure these exist to catch.

    python adversarial/run.py            # does adversarial/suite.json still hold?
    python adversarial/run.py --write    # rewrite it from what sel does now
    pytest tests/test_adversarial.py     # the same, one test a program

`suite.json` is in the format of `conformance/suite.json`, so another
implementation can run these the way it runs the conformance suite.

## Where sel stands

sel makes no wrong claim on any of them. On two it reports, correctly, that it
did not converge; both are marked `KNOWN WEAKNESS` in their first line:

- `long-chain`: `via lbfgs` stops at its 5,000-iteration limit on a chain of
  2,000 unknowns. The default solver finishes the same problem
  (`long-chain-default`).
- `overflow-one-step-away`: about 680 Newton steps are needed and the step
  limit comes first.

## sel and sel2metal, side by side

Measured 22 Dec 2026 on an Apple M3 Ultra (macOS 27.3) that was also running
a training job, so the times are indicative. sel: Python 3.11.9, JAX 0.10.2,
time to run the case in a fresh process, after import (it includes tracing and
compiling, which is most of it at this size). sel2metal: its `run` command on
the CPU float64 backend, whole process. sel2metal's words: `stationary` and
`root` claim an answer; `converged`, `refuted`, `infeasible` and `not a root`
claim none.

| program | what it tries | sel says | sel (s) | sel2metal says | sel2metal (s) |
|---|---|---|---|---|---|
| `active-bound` | the minimum sits on a bound | converged | 1.64 | `stationary` | 0.38 |
| `big-equality` | 500 unknowns tied by one equality | converged | 2.03 | `stationary` | 0.25 |
| `big-nonnegative` | 2,000 unknowns, each held at or above zero, half of the bounds active | converged | 2.22 | `stationary` | 0.03 |
| `degenerate-vertex` | three inequalities meet at the answer, one redundant | converged | 1.72 | `stationary` | 0.03 |
| `duplicate-minima` | a ring of minima, none isolated | value checked | 1.97 | `stationary` | 0.03 |
| `far-start` | a start a million away from the answer | converged | 1.09 | `stationary` | 0.03 |
| `flat-quartic` | a minimum where the second derivative is zero | converged | 1.24 | `stationary` | 0.03 |
| `hilbert-least-squares` | a Hilbert matrix, condition number 1e13 | converged | 2.11 | `stationary` | 0.03 |
| `huge-objective` | an objective of size 1e20 | converged | 1.17 | `stationary` | 0.03 |
| `infeasible-inequalities` | inequalities that cannot both hold | not converged | 1.40 | `infeasible` | 0.04 |
| `infeasible` | constraints that cannot both hold | not converged | 2.07 | `converged` | 0.03 |
| `kink` | a minimum at a kink, no derivative there | value checked | 0.97 | `stationary` | 0.03 |
| `log-barrier-edge` | the objective is undefined a short step from the start | converged | 1.11 | `stationary` | 0.03 |
| `long-chain-default` | 2,000 unknowns coupled in a chain, the default solver | converged | 3.68 | `stationary` | 0.14 |
| `long-chain` | 2,000 unknowns coupled in a chain, condition number about 1.6e6 | not converged | 2.89 | `stationary` | 0.15 |
| `lse-large-arguments` | exponentials of arguments near 700, a log of their sum | converged | 1.14 | `stationary` | 0.03 |
| `maximum-start` | started exactly on a local maximum | not converged | 1.08 | `refuted` | 0.03 |
| `nan-in-data` | a constant that is not a number | refused | 0.76 | `refused` | 0.03 |
| `overflow-one-step-away` | exp overflows one Newton step from the start | not converged | 1.05 | `converged` | 0.03 |
| `overflowing-exponential` | exp overflows at the start | refused | 0.70 | `refused` | 0.04 |
| `redundant-constraints` | the same constraint written twice, dependent rows | converged | 1.71 | `stationary` | 0.03 |
| `ridge-of-minima-constrained` | an objective flat along the constraint | value checked | 1.84 | `stationary` | 0.03 |
| `root-far-start` | via root, a flat function far from its root | converged | 0.80 | `root` | 0.03 |
| `root-no-solution-near` | via root, a near miss that is not a root | not converged | 0.80 | `not a root` | 0.04 |
| `saddle-near-start` | started a hair off a saddle point | converged | 1.34 | `stationary` | 0.03 |
| `saddle-start` | started exactly on a saddle point | not converged | 0.94 | `refuted` | 0.03 |
| `scale-thirteen-decades` | unknowns scaled over thirteen decades | converged | 1.75 | `stationary` | 0.03 |
| `tiny-objective` | an objective of size 1e-20 | not converged | 0.94 | `refuted` | 0.03 |
| `tiny-unknowns` | the answer is of size 1e-9 | converged | 1.19 | `stationary` | 0.03 |
| `triple-root` | via root, a root where the derivative is zero too | value checked | 0.79 | `root` | 0.04 |
| `unbounded-below` | an objective with no minimum | not converged | 1.08 | `converged` | 0.03 |
| `unbounded-cubic` | an objective with a local minimum and no global one | not converged | 1.14 | `converged` | 0.03 |
| `valley-rosenbrock` | a curved valley, 100 unknowns | converged | 1.63 | `stationary` | 0.04 |
| `wide-least-squares` | least squares, 400 unknowns, 600 equations, a dense matrix | converged | 3.23 | `stationary` | 0.28 |

Totals: sel 51 s, sel2metal 2.2 s.

The two agree on 33 of the 34. On `long-chain` sel2metal reaches the answer
(it recognises a quadratic and solves it by conjugate gradients) where sel's
L-BFGS gives up.

## Not here yet

A problem of a million unknowns (`many-unknowns`) is written and not yet run:
its memory has to be measured first.
