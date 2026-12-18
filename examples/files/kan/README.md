# A Kolmogorov–Arnold network you can read

![The three learned edges against the parts of the formula](kan.png)

**Every edge is its own learnable function, and nodes only add.** Each
edge is a Chebyshev series read at `tanh` of its input; the whole
network and its training objective fit in a dozen lines:

```math
\min_{A,B}\ \frac{1}{600}\sum_r\big(\mathrm{net}(A,B,X_r) - y_r\big)^2 + 10^{-9}\big(\lVert A\rVert^2+\lVert B\rVert^2\big),\qquad \mathrm{net} = \ell_B\circ\ell_A,\ \ \ell_C(x)_o = \textstyle\sum_{i,m} C_{oim}\,T_m(\tanh x_i)
```

```
layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]
  where T[b: 0..len(x)-1, i: 0..len(C[0])-1, m: 0..len(C[0,0])-1] = cheb(m, tanh(x[b, i]))
kan = @[A: [1, 2, K], B: [1, 1, K]] mean((net(A, B, X) - y)^2) + ...
```

Given 600 samples of `exp(sin(pi x) + y^2)`, a KAN with **27
parameters** recovers all three parts of the formula as readable
curves — without being told the parts. (The learned curves come out
sign-flipped; the affine factors cancel through the composition, which
is why the match is checked up to affine scale.)

Contributed from a live run (2026-12-17).

## Run it

```
python examples/files/kan/run.py
```

Trains in seconds and writes the figure above.

## What is checked

`reference.py` is sel-free numpy, including its own forward pass
through the learned coefficients:

- **The net generalises.** On 400 fresh points the training never
  saw, evaluated entirely in numpy, mean squared error is ~2e-6.
- **The inner edges are the parts.** The learned edge of `x` matches
  an affine image of `sin(pi x)`, and the edge of `y` an affine image
  of `y^2`, each with R² > 0.99 (observed: 1.0000).
- **The outer edge is an exponential.** Over the input range the
  inner edges actually produce, its log is affine with R² > 0.99
  (observed: 1.0000).

What is *not* claimed: that KANs beat MLPs in general. On a target
built from random tanh ridges — an MLP-shaped problem — a same-size
MLP wins. Each architecture wins on the problem built like itself;
a KAN is the one whose win you can read.

## Pointers

- `kan.sel` — the network, the data, the argmin.
- Liu et al., *KAN: Kolmogorov–Arnold Networks* (2024) — the
  architecture; the published comparison reaches the same verdict on
  symbolic targets.
