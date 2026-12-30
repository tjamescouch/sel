# Three valleys, and which one you are in

A surface with three wells and a ripple across it. A local solver answers
with a valley, not *the* valley:

```math
\begin{aligned}
\min_{x,y}\ V(x,y),\qquad V&=0.08\,(x^2+y^2)+0.45\sin2.1x\,\cos2.1y+0.55\cos\big(1.7\sqrt{x^2+y^2+0.2}\big) \\
&\quad-1.6\,e^{-(x-1.2)^2-(y-0.9)^2}-1.4\,e^{-(x+1.3)^2-(y-1)^2}-1.3\,e^{-(x-0.2)^2-(y+1.4)^2}
\end{aligned}
```

```sel
well = @[x: R, y: R] V(x, y)
well via lbfgs >> newton start x: 1.0, y: 0.8
```

```
python examples/files/wells/run.py          # a few seconds; writes wells.png
```

<img src="wells.png" width="760" alt="The surface with three starred minima at depths -2.067, -1.896 and -1.663; lines run from twelve starting points to the valley each one reached">

All twelve answers are certified, and all twelve are right about what they
claim: the gradient is zero and the surface curves up in every direction. Only
four of them are the lowest point. The start at (-2, -2) does not even fall
into the nearest valley.

So read a certificate as "this is a minimum", and look around before reading
it as "this is the minimum". Two ways to look:

- `well via lbfgs seeds 0..9` tries ten starts, and the witness says whether
  they agree.
- `w.problem.objective(points)` is the solver's own objective at any points
  you like. The background of the picture is drawn with it.

**What is checked.** A numpy copy of the surface is searched on a 601 by 601
grid and each low point polished by scipy. It finds exactly three valleys in
the window. Every SEL answer is one of them, to 1e-6 in position and 1e-10 in
depth, and the twelve starts reach all three.
