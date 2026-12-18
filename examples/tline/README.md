# Transmission lines: the argmins hiding in the telegrapher's equations

Four selections, from the cross-section to the Smith chart to Fano's
limit. Normalized units throughout (eps = mu = 1, Z0 = 1 on lossless
lines).

<img src="tline.png" width="980" alt="Coax potential from the argmin, the lossy standing wave on its closed form, the single-stub walk to the Smith chart's center, and the broadband match above Fano's floor">

**1. Z0 is a ratio of two argmins.** The coax's capacitance per unit
length is Dirichlet's principle -- the potential minimizes stored energy,
`C = 2W` at unit voltage -- and its inductance is the magnetostatic dual,
`L = 1/(2W)` at unit flux. Both land on the log closed forms (2.2e-9,
6.7e-11), and their product lands on the TEM identity `LC = mu eps`: for
the coax the two Laplace problems literally coincide, which is the
symmetric case of exactly why that identity holds for every TEM line.
`Z0 = sqrt(L/C) = 0.17485` -- a 65.9-ohm air line for `b/a = 3`.

```math
\min_{f}\ \int_a^b\pi\,r\,f'(r)^2\,dr\quad\text{s.t.}\quad f(a)=1,\ f(b)=0\qquad\text{(the coax potential; }C\text{ and }L\text{ fall out of the minimum)}
```

```sel
cw = @[f: R -> R] int[r: a..b] pi * r * (('[r] f(r))^2)
  st f(a) = 1, f(b) = 0
```

**2. The lossy line is one least-squares selection.** There is no minimum
principle for the dissipative dynamics -- that is physics, not a
formulation gap -- but the time-harmonic steady state is the zero of the
first-order system's residual, with the drive and the load as equality
constraints on the four field components (complex V and I split re/im).
The input impedance matches the tanh transformation -- the Smith chart's
rotation, as a formula -- to 2.2e-16, and the whole standing-wave profile
matches the two-wave closed form to 4.2e-16.

**3. The Smith chart's center is the argmin.** Single-stub matching
minimizes the residual reflection over (line length d, stub length ls).
Starting from a two-decimal chart reading, newton lands on `|Gamma| =
6e-32` at the chart's own closed-form solution (both to 2.2e-16, modulo
the pi periodicity). The picture draws the maneuver on an actual Smith
chart: rotate along constant |Gamma|, then slide down the unit-conductance
circle into the center -- the maximum-power-transfer point.

**4. Fano's wall.** Broadband matching of a parallel-RC load through a
lossless ladder is a minimax selection: an epigraph variable above
`|Gamma(omega)|^2` at every sampled frequency. The argmin agrees with an
independent 60-start Nelder-Mead to 3.4e-9, cuts the worst-case
reflection from 0.832 to 0.568 -- and both optimizers switch the third
element off: for this load and band, two elements are already minimax-
optimal in the family. Fano's integral limit says no lossless network of
any complexity beats `exp(-pi/(RCB)) = 0.208` worst-case over this band;
the asserted checks are the rigorous floor and the integral budget
(0.662 <= pi/C = 1.571). The gap to the wall is the price of a short
ladder -- and the minimax optimum honestly trades the low band edge away
(slightly worse than bare there) to buy down the worst case.

Checks (`reference.py`, `tests/test_tline.py`): the log closed forms and
the TEM product; the tanh impedance transformation and the exact two-wave
profile; the Smith chart's bracketed (d, ls) solutions; scipy multi-start
Nelder-Mead on the same minimax, Fano's floor as an inequality the
optimum must respect, and the integral budget it must spend within.
