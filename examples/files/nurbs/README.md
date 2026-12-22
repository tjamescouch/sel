# Rational NURBS surface fitting, control net and weights together

![Bicubic rational NURBS calla lily fit beside its solved weighted control net](nurbs.png)

**Exact Cox–de Boor rational B-splines inside one argmin.** A polynomial
B-spline fixes every control weight to 1; a **NURBS** (Non-Uniform Rational
B-Spline) surface carries positive weights $W_{i,j}$ alongside its control net
$P_{i,j}$, so rational projections can bend tight flares and curved rims that
polynomials miss:

```math
S(u,v) = \frac{\sum_{i,j} N_{i,3}(u)\,N_{j,3}(v)\,W_{i,j}\,P_{i,j}}{\sum_{i,j} N_{i,3}(u)\,N_{j,3}(v)\,W_{i,j}},\qquad \min_{P,\,\ell}\ \frac{1}{M^2}\sum_{k,l}\|S(u_k,v_l)-T(u_k,v_l)\|^2 + 10^{-4}\sum_{i,j}\ell_{i,j}^2,\quad W_{i,j}=e^{\ell_{i,j}}
```

```
nurbs = @[P: [7, 6, 3], lw: [7, 6]] fit_loss(P, exp(lw)) + 1e-4 * sum(lw^2)
```

Both the 7×6 bicubic control net and its 42 rational weights are optimised
jointly over non-uniform clamped knot vectors to fit a blooming calla lily,
with the uniform-weight B-spline ($W \equiv 1$) solved right beside it on the
same net. Unlocking the rational weights drops the surface MSE by **38×**
(RMSE 0.0623 down to 0.0101), with Newton certifying a strict local minimum
(positive-definite Hessian) in two steps after L-BFGS.

## Run it

```
python examples/files/nurbs/run.py
```

Both solves finish in a few seconds and are checked against `reference.py`.

## What is checked

`reference.py` is sel-free numpy and scipy, rebuilding Cox–de Boor and both
solves independently:

- **NURBS basis and geometry invariants.** Partition of unity
  ($`\sum_i N_{i,3}(u) = 1`$, $`\sum_j N_{j,3}(v) = 1`$) and non-negativity
  across the entire parameter domain including clamped endpoints; exact
  interpolation of the four corner control points; and convex-hull containment
  of the evaluated surface.
- **The polynomial B-spline matches linear least squares.** `bspline` agrees
  with `numpy.linalg.lstsq` on the control net to $`10^{-6}`$ and on MSE to
  $`10^{-10}`$.
- **The rational NURBS fit matches scipy L-BFGS-B and beats the B-spline.**
  `nurbs` agrees with an independent analytical-gradient `scipy.optimize.minimize`
  solve on objective, control net, and weights, and achieves more than 20×
  lower surface MSE than uniform weights on the same 7×6 net.

## Pointers

- `nurbs.sel` — Cox–de Boor `N0`–`N3`, target calla lily `tx`/`ty`/`tz`, the
  rational `nurbs` and polynomial `bspline` selections, and `picture`.
- Piegl & Tiller, *The NURBS Book*, for clamped Cox–de Boor recursion and
  rational surface geometry.
