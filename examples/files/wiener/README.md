# Selections under a Wiener process

Two pieces of stochastic calculus written as selections. The noise is a
drawn vector (`E[z ~ N(zs, 1)]`), the dynamics are a recurrence in the
`where` block -- Euler-Maruyama without saying so -- and the gradients
flow through the sampled paths because continuous draws are
reparameterised.

```math
\min_{h,\,c}\ \mathbb E_{z\sim\mathcal N(0,1)}\Big[\big((S_T-K)^+-\,c-\textstyle\sum_t h(t\,\Delta t,\,m(S_t))\,(S_{t+1}-S_t)\big)^2\Big],\qquad S_{t+1}=S_t\,(1+\sigma\sqrt{\Delta t}\,z_t),\ S_0=1,\quad m(s)=\tfrac{\ln s+1}{2}
```

```
python examples/files/wiener/run.py            # about 20 s; writes wiener.png
```

<img src="wiener.png" width="860" alt="GBM candles and paths, the learned hedge against Black-Scholes delta, the hedged P&L collapse, and the Kelly point">

* **`kelly.sel` -- how much to bet.** A fraction of wealth rides a
  geometric Brownian market; the selection maximises expected log
  terminal wealth. Three iterations of L-BFGS on 4,096 fixed paths land
  on f* = 0.830 against Merton's closed form (mu - rf)/sig^2 = 0.816 --
  the gap is Monte Carlo plus time-discretisation, and a fresh numpy
  simulation of the growth curve puts the sel argmax at its top.
* **`hedge.sel` -- an option hedged with no formula in sight.** The
  unknown is a whole trading strategy h(t, moneyness) (a 2-D Chebyshev
  surface) plus a premium c; the objective is the variance of the hedged
  book: sell the call, collect c, trade h along each sampled path, square
  what is left at expiry. The argmin *rediscovers Black-Scholes*: the
  premium lands within 0.3% of the BS price and the learned strategy
  matches the BS delta to a few hundredths across times and strikes --
  none of which appears anywhere in the program. Out of sample, on fresh
  numpy paths, the hedge collapses the book's risk about sevenfold.

The hedge's witness honestly refuses to certify: the payoff has a kink
(`max`), and the witness says so -- "the objective is not smooth (max), so
the gradient test of convergence is unreliable -- check the solution
directly". That is what `check()` does: every claim above is verified
against `reference.py`'s closed forms and an independent out-of-sample
simulation, not against the witness.
