# An isosurface as an argmin

![Dual contouring of a cube minus a ball](dualcontour.png)

**Dual contouring with no lookup table.** Every grid cell chooses one
vertex: the point that best lies on all the tangent planes where the
surface crosses the cell's edges. That choice is a least-squares
problem per cell, so the whole extraction is a single `argmin`:

```math
\min_{v}\ \sum_{\text{cells}}\sum_{e\,\in\,\text{hit edges}}\big(\nabla f(p_e)\cdot(v_c - p_e)\big)^2 + 10^{-3}\lVert v\rVert^2
```

```
surface = @[v: [n, n, n, 3]] sum(hit * (r - q)^2) + 0.001 * sum(v^2)
  where r[i, j, k, e] = +[d: 0..2] W[i,j,k,e,d] * v[i,j,k,d]
```

The field is a cube minus a ball — sharp edges and a curved carve in
one shape, which is exactly the case marching cubes rounds off and
dual contouring keeps.

Contributed from a live run (2026-12-17).

## Run it

```
python examples/files/dualcontour/run.py
```

Solves in a few seconds, checks the result against the field itself,
and draws the point cloud above.

## What is checked

`run.py` re-derives everything it asserts from `reference.py`, which
is sel-free numpy:

- **The crossing cells are found.** `reference.cells_with_crossings()`
  recomputes the sign changes on all 12 edges of every cell directly
  from the field; the solve must place surface in those cells.
- **Every chosen vertex sits on the surface.** `|f|` at each vertex is
  below 0.3 of a cell size; the observed median is ~0.002 at cell size
  0.103.
- **The failure mode is the known one, and it is counted.** Along the
  cube's edges the two face planes are the only constraints, the
  normal equations are degenerate along the edge direction, and the
  vertex slides out of its cell — the classic dual-contouring
  degeneracy. The check requires at least 65% of vertices to stay
  home (observed: 71%, with the honest half-cell bound) and that the
  sliders still lie on the surface. The figure draws only the vertices
  that stayed in their cell.

## Pointers

- `dualcontour.sel` — the whole method; the argmin is three lines.
- Ju, Losasso, Schaefer, Warren, *Dual Contouring of Hermite Data*
  (SIGGRAPH 2002) — the method this reproduces, there solved cell by
  cell with QR; here it is one global least squares.
