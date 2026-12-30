# Choreographies: the figure-eight as a seed-selected minimum of the action

![Three bodies on one closed curve: the figure-eight](choreo.png)

Three equal bodies under Newtonian gravity, each chasing the next around
a single closed curve, one third of a period apart. The whole problem is
one selection over the curve's Fourier coefficients:

```math
\min_{A,B}\ \tfrac{n}{2}\,\overline{|\dot q|^2}+\tfrac{n}{2}\sum_{d=1}^{n-1}\overline{\Big(\big\|q(t)-q(t+\tfrac{2\pi d}{n})\big\|^2+\mathrm{soft}\Big)^{-1/2}},\qquad q(t)=\Big(\sum_k A_k\cos\,(k{+}1)t,\ \sum_k B_k\sin\,(k{+}1)t\Big)
```

```
orbit = @[A: [K], B: [K]] action(A, B)
```

where `action` is the classical least-action functional -- mean speed
squared plus mean inverse separations (`choreo.sel`). Nothing in the
program names an orbit; minimising the action *is* the physics, and the
figure-eight of Chenciner and Montgomery (2000) is the strict local
minimum the Lissajous seed selects.

Two choices make it work:

- **Symmetry by basis.** `x` is a cosine series and `y` a sine series,
  which quotients out rotation, translation and time-slide, and sharpens
  the minimum from flat to strict. It does not exclude the circle: the
  circle fits this same basis, which is why the seed matters.
- **A seed in the right valley.** The Lissajous curve `x = cos t,
  y ~ sin 2t` is already an eight; the action does the rest. Be precise
  about what the solver finds: the circle fits this same basis and has
  *lower* action, 3.1201 against 3.8789 (a circle-ish seed converges to
  it), so the eight is a strict local minimum selected by the seed --
  not the argmin of `orbit` as written, and not the least in its
  symmetry class.

The solve climbs a spectral ladder, K = 8, 16, 32 harmonics, each rung
warm-starting the next, about five seconds a rung.

The checks are sel-free (`reference.py`): RK4 integrates Newton's
equations from the solved state and the bodies must stay on the curve
(deviation 2e-6 over a full period at K = 32, falling with the ladder
from 3e-1 at K = 8); the action is re-measured by trapezoid from plain
samples (agrees to 1e-9); and the shape is classified by its radii --
the eight crosses its own origin, the circle never does.

```sh
python examples/files/choreo/run.py        # solves, checks, writes choreo.png
```
