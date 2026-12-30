# The travelling salesman, by elastic net

A combinatorial problem attacked with a continuous relaxation, measured
honestly. A closed ring of 2.5n points is pulled by every city through a soft
minimum (the `logsumexp` is the log partition of the softmin distribution
`%[j]` over ring points) and by its own tension; `run.py` anneals the
temperature over 25 warm-started solves of the one selection in `tsp.sel`
(Durbin & Willshaw, 1987), then reads the tour off the hardened ring.

```math
\min_{y}\ \beta\,\overline{\|y_{j+1}-y_j\|^2}-\alpha\,\overline{\mathrm{lse}_j\big(-\|C_i-y_j\|^2/2\kappa^2\big)},\quad y_M=y_0\qquad\text{(an elastic net pulled onto the cities)}
```

```
python examples/files/tsp/run.py            # about a minute; writes tsp.png
```

<img src="tsp.png" width="800" alt="The elastic ring annealing onto 40 cities, the tour it reads off beside 2-opt's, and a small instance where it misses the brute-force optimum">

```math
\begin{aligned}
\mathrm{net}&=\arg\min_{y\in\mathbb R^{M\times2}}\ b\ \mathrm{mean}(\mathrm{seg})-a\ \mathrm{mean}(\mathrm{att}) \\
D_{ij}&=(C_{i0}-y_{j0})^2+(C_{i1}-y_{j1})^2,\qquad \mathrm{att}_i=\log\sum_j e^{-D_{ij}/(2k^2)} \\
\mathrm{seg}_j&=\big(y_{(j+1)\bmod M,\,0}-y_{j0}\big)^2+\big(y_{(j+1)\bmod M,\,1}-y_{j1}\big)^2
\end{aligned}
```

```sel
net = @[y: [M, 2]] b * mean(seg) - a * mean(att)
  where D[i: 0..n-1, j: 0..M-1] = (C[i, 0] - y[j, 0])^2 + (C[i, 1] - y[j, 1])^2
        att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))
        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2
```

* On 40 cities the net's tour is 0.4% longer than 2-opt's best of twenty
  restarts (and shorter than its best of five).
* On ten 8-city instances, against brute force: 4 exact optima, mean gap 3.9%,
  worst 20.5%. The relaxation is **not exact**, and no gradient witness can
  certify a discrete tour -- the honest check is enumeration where affordable
  and local search where not. Contrast [paths](../paths/README.md), whose LP dual is
  exact.
* Every tour is verified to visit each city exactly once (each city must claim
  its own ring point).
* The annealing schedule is a hyperparameter like any other: a slower
  schedule (x0.93 over 40 stages) did no better on the small batch and made
  the 40-city tour worse (5.291 against 5.217) -- a different basin, not a
  refinement.
