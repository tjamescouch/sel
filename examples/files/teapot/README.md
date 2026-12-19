# A teapot made of formulas

There is no mesh here. Each part of the pot is a function that says how far
away its surface is, negative inside. A soft minimum welds the parts together,
and the program that follows them to a picture is sel as well: the walk along
each ray, the shadows and the colours.

```math
\operatorname{smin}_k(a,b)=\min(a,b)-\frac{\max(k-|a-b|,0)^2}{4k},\qquad
t_{j}=t_{j-1}+0.9\,d(o+t_{j-1}r),\qquad n=\frac{\nabla d}{\lVert\nabla d\rVert}
```

```sel
smin(a, b, k) = min(a, b) - max(k - abs(a - b), 0.0)^2 / (4.0 * k)
gx(x, y, z) = '[x] sum(scene(x, y, z))
T[k: 0..200] = T[k-1] + 0.9 * scene(o[0] + T[k-1] * dx, o[1] + T[k-1] * dy, o[2] + T[k-1] * dz)
```

```
python examples/files/teapot/run.py          # about twenty seconds; writes teapot.png
```

<img src="teapot.png" width="860" alt="A glazed brown teapot with spout, handle, lid and knob on a grey floor, with a soft shadow; beside it the surface normals as colours, and the light after shadowing">

If the distance to the nearest surface is `d`, a ray can move `d` in any
direction without hitting anything. So the walk is a recurrence: step by 0.9
of the distance, two hundred times, for every pixel at once. The normals the
light needs are the derivative of the same distance, written `'[x]`, so nothing
is estimated from neighbouring points.

The 0.9 is there because a squashed ball's formula is only close to a true
distance. Walking 0.9 of it is safe as long as it never climbs faster than
1/0.9 = 1.11 per unit moved. At five thousand points around the pot the
steepest is 1.002.

**What is checked.** `reference.py` builds the same pot in numpy and follows
1,500 rays by brute force: seven thousand small even steps, using only the
sign of the distance, then bisection. The field agrees to 1e-12, the place
each ray lands to 0.02 at worst and 1e-6 typically, and the normals to 1e-5
against finite differences. At most 3 rays in the 1,500 may disagree about
hitting at all. Those graze an edge, where the steps become tiny and two
hundred are not always enough. The shading is a matter of taste and is not
checked.
