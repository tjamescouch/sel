# Minimal surfaces from marching tetrahedra, inside an argmin

![Schwarz P and Neovius surfaces found by minimising extracted area](schwarz.png)

**Differentiable marching cubes with no lookup table.** Each grid cube
splits into 6 tetrahedra; the field is linear inside one, so the area
of its zero surface is a closed-form quadratic spline of the sorted
corner values (`cut` in `schwarz.sel` — eight lines, no 256-entry
table). That makes the extracted area differentiable in the field, so
the field itself can be the unknown:

```math
\min_{a\in\mathbb{R}^5}\ \operatorname{area}\{\,F_P(a) = 0\,\}\qquad\text{(marching-tetrahedra area of the level set)}
```

```
schwarz = @[a: [5]] area(FP(a))
```

Minimise the area of the extracted surface over a family of fields
with cubic symmetry, and triply periodic minimal surfaces come out.
Two different starts find two different published surfaces — **the
topology changes by itself** between them (genus 3 against genus 9).

Contributed from a live run (2026-12-17).

## Run it

```
python examples/schwarz/run.py
```

Both solves take seconds; the checks triangulate both results and
measure them.

## What is checked

`reference.py` is sel-free numpy, and builds the surface a different
way: explicit marching tetrahedra producing actual triangles, welded
into a periodic mesh.

- **The closed-form area is the area of the real triangulation.** For
  both solved fields the spline formula and the summed triangle areas
  agree to a fraction of a percent — the formula is exact for the
  same geometry, so this validates the no-table construction.
- **The first minimum is Schwarz P.** Its area lands on the published
  2.345103 to grid accuracy (observed 2.347 on the 32³ grid), and the
  welded mesh has Euler characteristic −4: genus 3, the published
  genus of P in the unit cell.
- **The second minimum has Neovius topology.** The welded mesh's main
  component has Euler characteristic −16: genus 9, the published
  genus of Neovius. (Two zero-area speck components are discarded,
  and the genus computation refuses non-manifold meshes rather than
  guess.)

What is *not* claimed: that gradient descent can open a hole in a
solid region. Gradients only exist where there is already surface;
the run that moves between genera does it by pinching and merging
surface it already has.

## Pointers

- `schwarz.sel` — the whole method: `cut` (area in one tetrahedron),
  `area` (the six tetrahedra per cube), `sym`/`FP` (the search family).
- Schoen's survey of triply periodic minimal surfaces for the
  published areas and genera.
