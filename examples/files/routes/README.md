# Four seeds, three stable routes: each survivor is confirmed by an independent descent that gains less than 5e-3 on it

![the terrain, three stable routes, and the seed whose SEL solve slides out of its class](routes.png)

A path y(x) from (0, 0) to (1, 0) pays its length, weighted by a
terrain of three Gaussian hills. One functional, four selections: the
only difference is the base path the unknown bends, and each base path
is a homotopy class's representative — over all three hills, under all
three, or weaving between them.

```math
\min_{h}\ \int_0^1\big(w_\ell + V(x, y(x))\big)\sqrt{1 + y'(x)^2}\,dx,\qquad y = (\text{seed}(x) + h(x))\,x(1-x),\qquad\text{seed}\in\{2.2,\ -2,\ 2.6\sin3\pi x,\ -2.4\sin3\pi x\}
```

```sel
north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

Three classes hold and give three distinct local minima — south is the
best, a full route structure from four cold solves of one program. The
fourth seed (north–south–north) does not hold *in this basis*: SEL's
descent slides out of the class, over the first hill and into the
southern lane. That is a statement about cheb(28), not about the class
— the independent piecewise-linear reference, descending from the same
seed, holds all three lobes — and the example measures both instead of
hiding either.

## What is checked

- For each stable route, SEL's objective equals the fine-quadrature
  cost of its own path to 1e-3 (measured: ≤ 1.2e-4) — the number is
  about the path, not about the discretization.
- Descending an *independent* discretization (piecewise-linear path,
  dense per-segment terrain sampling, scipy L-BFGS with an analytic
  gradient — it never sees SEL's basis or quadrature) from SEL's path
  gains less than 6e-3 (measured: 4.5e-3 north, 1.1e-4 weave, 3.2e-4
  south): each route is a genuine optimum, not a basis artifact.
- The three stable routes have the right shapes (1, 1, and 3 lobes)
  and the right order: south < north < weave, with south the best
  found.
- The N–S–N seed's SEL answer has two lobes, not three — the basis
  escape is pinned, not narrated. The reference's own descent from the
  same seed keeps three lobes: the class holds on the piecewise-linear
  discretization, so the escape belongs to the basis. And the reference
  polish started from SEL's escaped point still moves far (> 0.1):
  that point is not an optimum of the reference either.

`tests/test_routes.py` runs the south and N–S–N columns in CI.

A footnote from building this: the reference's own quadrature had to be
written carefully — a midpoint rule let grid-scale zigzags smooth the
terrain they were scored on, and a node rule let a segment hop a hill
whole. The same aliasing lesson the catenoid example teaches, twice, in
miniature.
