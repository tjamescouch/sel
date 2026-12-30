# Which ball made this picture?

A ray tracer turns a scene into a picture. Here it is the loss, so the
solver runs it backwards: 32 by 32 pixels go in, and the ball's centre,
radius and colour come out.

```math
\min_{c,\,r,\,a}\ \sum_{k\in\{\mathrm{red},\,\mathrm{green},\,\mathrm{blue}\}}\big\lVert k-\mathrm{shade}(c,\,r,\,a_k,\,\mathrm{sky}_k)\big\rVert^2\quad\text{s.t.}\quad0.15\le r\le1.5,\quad0\le a_k\le1
```

```sel
fit = @[cx, cy, cz, r, cr, cg, cb] ||red - shade(cx, cy, cz, r, cr, sky(0.04, 0.05))||^2
                                 + ||green - shade(cx, cy, cz, r, cg, sky(0.05, 0.07))||^2
                                 + ||blue - shade(cx, cy, cz, r, cb, sky(0.13, 0.16))||^2
  st r >= 0.15, r <= 1.5, cr >= 0, cr <= 1, cg >= 0, cg <= 1, cb >= 0, cb <= 1
```

```
python examples/files/raytrace/run.py          # a few seconds; writes raytrace.png
```

<img src="raytrace.png" width="860" alt="Top: the picture of an orange ball, the small blue ball the fit starts from, and the fitted ball, identical to the first. Bottom: a hard-edged picture of the ball, and a side view where balls of different size and distance all fill the same cone from the camera">

`shade` sends one ray per pixel at one sphere and adds a distant light, a
highlight and a dark sky. A ray that misses the ball says nothing about which
way to move it, so the outline is blurred: just outside the ball there is
still a slope to follow. From a blue ball in the wrong place, all seven
numbers come back to 1e-9.

**What a picture cannot say.** Give the same program a picture with a hard
edge, as a camera would take, and it gets the direction, the apparent size and
the colour right to within 1%, and puts the ball more than twice too far away.
That is not the solver's fault. With a distant light, a ball twice as far and
twice as big makes exactly the same picture. The first fit could tell them
apart only because the blur has a fixed width in the scene's own units, and so
gives the scale away. Distance from one picture has to come from something
else: a known size, a second camera, a nearby lamp.

The start matters too. If it does not overlap the ball in the picture, the fit
can settle somewhere else and still be certified, because a certificate is
about the bottom of one valley (see [`wells`](../wells/README.md)).

**What is checked.** The pictures are made by a separate renderer in numpy. The
seven numbers match to 1e-6. Doubling size and distance together changes the
hard-edged picture by less than 1e-12. The hard-edged fit has the direction,
apparent size and colour to 1% and the distance wrong by more than double. A
start that misses the ball converges to the wrong answer.
