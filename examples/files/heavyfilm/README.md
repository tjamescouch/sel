# A soap film under its own weight, up to the load where none can hang

`heavyfilm.sel` stretches a film across a flat, level square frame and turns
gravity on. Tension wants little area; weight wants low area. A patch at
height `u` costs its area times `1 + k u`, and that factor is the only change
from [soapfilm](../soapfilm/README.md):

```math
\min_{v}\ \int_0^1\int_0^1 (1 + k\,u)\,\sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = g + x(1-x)\,y(1-y)\,v(x,y)
```

```sel
film = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (1 + k u(x, y)) sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
film via newton disc v: cheb(12, 12)
```

```
python examples/files/heavyfilm/run.py          # about 40 s; writes heavyfilm.png
```

<img src="heavyfilm.png" width="860" alt="Left: the film at k = 1.99 sagging 0.29 of the frame side. Right: sag against load, SEL's certified films on the triangulated film's curve, which turns back at k = 1.992">

**There is a heaviest film.** The sag grows faster than the load, and at
k = 1.992 the curve turns back. Beyond that nothing balances. SEL certifies
the film at 1.99. At 2.00 the solve falls away to an energy of minus billions
and the witness reports NOT converged.

**The film is a local minimum, never a global one.** Below a depth of `1/k`
the factor `1 + k u` is negative and more area is cheaper, so the energy has
no floor at any load. The film that hangs is the one near the frame, and the
witness claims only a strict local minimum.

**Between two walls it is a catenoid.** If the film is the same all along
`y`, put `w = 1 + k u`. The energy becomes `(1/k) int w sqrt(k^2 + w'^2) dx`,
the area of a surface of revolution. So the film is a catenary, and the most
it can carry is 1.3255, the same number at which the film between two rings
breaks in [catenoid](../catenoid/README.md). All four edges together carry
half as much again.

## How heavy is a real one?

`k = density * g * thickness * side / (2 * tension)`. For a water film one
micron thick with a surface tension of 0.025 N/m, `k` is 0.2 per metre of
frame. A 10 cm frame sags 0.14 mm. Reaching the limit would take a frame about
10 m across.

That is the model's answer, for a film of one thickness and one tension. A real
film drains, so it thickens toward the bottom, and it carries part of its weight
by varying its tension with height. Neither is modelled here.

## What is checked

- **Closed form.** With the open edges held on the catenary, the full
  two-dimensional solve returns it: heights to 1e-10 and energy to 1e-12, at
  k = 0.5, 1.0 and 1.3.
- **A different film.** `reference.py` builds the square film from flat
  triangles, fixes the sag and solves for the load, with no SEL. At all eight
  loads the two agree on the load and the shape to 2e-4 (measured 3e-5 and
  2e-5) once the mesh's `h^2` error is extrapolated away.
- **The limit.** The triangulated film's largest load extrapolates to 1.992.
  Past the turn its Hessian has a negative eigenvalue: those films balance but
  are not minima.
- **Light films.** At k = 0.02 the sag is within 0.1% of the linear law,
  0.0737 k.
- **The refusal.** At k = 2.0 the witness is NOT converged, from a cold start
  and from the film at 1.99, and its energy is far below zero where every
  hanging film's is above 0.9.

`tests/test_heavyfilm.py` runs one case of each in CI.
