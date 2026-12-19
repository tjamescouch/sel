# Every energy of a ring, from one solve

Sixteen sites in a circle. Each is coupled to its neighbours, the link from
site 15 back to site 0 is half as strong, the ground rises and falls once
around, and a faint long-range term ties everything together. The state of
least energy is a selection:

```math
\min_{v}\ v^\top K v\quad\text{s.t.}\quad v^\top v = 1
```

```sel
ground = @[v: [n]] v . (K v) st v . v = 1
ground via eigen
```

```
python examples/files/ring/run.py          # a few seconds; writes ring.png
```

<img src="ring.png" width="860" alt="Left: sixteen sites in a circle, sized and coloured by the lowest state's amplitude, largest at sites 8 to 10 where the ground is lowest. Right: all sixteen energies from -0.88 to 4.23, two of them negative">

`via eigen` recognises that shape and takes the lowest eigenpair directly, so
the answer is the global one, with no start and no iteration. It had to
compute the other fifteen energies on the way, and `w.spectrum` keeps them.
Two are negative: this ring has two states that hold energy below zero. The
lowest gathers where the ground is low, around site 9.

**What is checked.** The matrix is written out again entry by entry in plain
Python. All sixteen energies match numpy's to 1e-12, and so does the state, up
to its sign.
