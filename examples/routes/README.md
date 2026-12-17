# Four seeds, three stable routes: each survivor is confirmed by an independent descent that gains less than 5e-3 on it

![the terrain, three stable routes, and the seed that slid out of its class](routes.png)

A path y(x) from (0, 0) to (1, 0) pays its length, weighted by a
terrain of three Gaussian hills. One functional, four selections: the
only difference is the base path the unknown bends, and each base path
is a homotopy class's representative — over all three hills, under all
three, or weaving between them.

```sel
north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

Three classes hold and give three distinct local minima — south is the
best, a full route structure from four cold solves of one program. The
fourth seed (north–south–north) does not hold: smooth descent slides
out of the class, over the first hill and into the southern lane. The
example measures that instead of hiding it, and the independent
reference agrees the class is unstable.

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
- The N–S–N seed's answer has two lobes, not three — the class escape
  is pinned, not narrated — and the independent descent started from
  that point slides much further still (> 0.1), so both methods agree
  the class is unstable.

`tests/test_routes.py` runs the south and N–S–N columns in CI.

A footnote from building this: the reference's own quadrature had to be
written carefully — a midpoint rule let grid-scale zigzags smooth the
terrain they were scored on, and a node rule let a segment hop a hill
whole. The same aliasing lesson the catenoid example teaches, twice, in
miniature.
