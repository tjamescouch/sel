# A magnetic pendulum: which magnet does it end over?

![The basins of three magnets under a damped pendulum, interleaved in bands](magnet.png)

A damped pendulum swings over three magnets. Every pixel is a starting point,
released at rest; the colour is the magnet it ends over and the brightness is
how soon it settled there. Near each magnet the answer is plain. Further out
the three basins fold into each other in ever finer bands, and a small change
in where the pendulum starts changes where it stops.

```math
\ddot{\mathbf r} = \sum_{m=1}^{3} \frac{\mathbf r_m - \mathbf r}{\left(|\mathbf r_m - \mathbf r|^2 + h^2\right)^{3/2}} - k\,\mathbf r - b\,\dot{\mathbf r}
```

There is no selection in this program: it is four recurrences, stepped 1,500
times for every pixel at once.

```math
\begin{aligned}
\mathit{VX}_t&=\mathit{VX}_{t-1}+dt\,f_x(X_{t-1},Y_{t-1},\mathit{VX}_{t-1}) \\
X_t&=X_{t-1}+dt\,\big(\mathit{VX}_{t-1}+dt\,f_x(X_{t-1},Y_{t-1},\mathit{VX}_{t-1})\big),\qquad t=0,\dots,T
\end{aligned}
```

```
VX[t: 0..T] = VX[t-1] + dt fx(X[t-1], Y[t-1], VX[t-1])
X[t: 0..T]  = X[t-1] + dt (VX[t-1] + dt fx(X[t-1], Y[t-1], VX[t-1]))
```

That is semi-implicit Euler: the velocity moves first and the position uses
the new velocity. A recurrence reads step `t-1`, so the position's line
repeats the force.

## Run it

```
python examples/files/magnet/run.py
```

About a minute, and about 7 GB at its peak. A recurrence keeps every step of
its trajectory, so `magnet.sel` computes a band of 40 rows (`i0` is the first)
and `run.py` runs the 16 bands of the 640 by 640 picture one after another.

## What is checked

`reference.py` is sel-free numpy and scipy.

- **Every point has settled.** At the end each of the 409,600 pendulums is
  within 0.055 of a magnet (not on it: gravity pulls each rest point a little
  toward the centre).
- **The same scheme in numpy gives the same snapshots.** On 32 rows of the
  picture, all 15 snapshots agree to 5e-10.
- **The picture has the pendulum's symmetries.** Mirrored top to bottom, with
  the two left magnets swapped, it is the same on every pixel. Turned by 120
  degrees, each point ends over the next magnet round on 96.7% of points; the
  square grid does not turn onto itself, so points beside a basin's edge land
  on a neighbour that can belong to another basin.
- **A different method agrees on where the pendulum ends.** scipy's adaptive
  Runge-Kutta (DOP853, tolerance 1e-11) on the same equations, from 200 of the
  starting points, ends over the same magnet from 199. The one that differs is
  what the picture is about: beside a basin's edge the fixed step and the exact
  motion part ways.

## What it is not

The fixed step (`dt = 0.03`) is an approximation to the motion, and the fine
bands are where it matters. The picture is the basins of this scheme, which
agree with the true pendulum's on all but a few points near the edges.

## Pointers

- `magnet.sel`: `pull` is one magnet's force along one axis; `fx`, `fy` add the
  three magnets, gravity and friction; `sx`, `sy` are 15 snapshots of the
  position, one every 100 steps.
- Its constants: the picture is `n` by `n` and the file computes rows `i0` to
  `i0 + r - 1`; `T` steps of `dt`; `C` snapshots, one every `Q` steps; `L` is
  the half-width of the view; `k` is gravity, pulling back to the centre, `b`
  friction and `h2` the squared height of the bob above the magnets. The
  magnets sit on the unit circle, 120 degrees apart.
- Worth changing: `b` (friction; lower gives finer bands and needs a larger
  `T`), `h2` (the squared height of the bob; lower makes the magnets pull
  harder), `L` (the half-width of the view).
