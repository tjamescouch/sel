# Steam reforming: chemical equilibrium without writing a reaction

Most hydrogen is made by passing methane and steam over a hot catalyst. Leave
the gas long enough and it settles at the composition with the least Gibbs
energy. That is a selection: state the species and the atoms they hold, and
minimise.

```math
\min_{n\ge0}\ \sum_i n_i\Big(\frac{\mu_i(T)}{RT}+\ln\frac{P\,n_i}{\sum_j n_j}\Big)\quad\text{s.t.}\quad A\,n=b
```

$A$ counts the C, H and O atoms in each species and $b$ counts them in the
feed, 1 CH₄ + 3 H₂O. For an ideal gas this energy is convex, so the minimum
found is the only one.

```math
\mathrm{eq}=\arg\min_{n\in\mathbb R^5}\ \sum_i n_i\Big(\mu_i+\log\frac{P\,n_i}{\sum_j n_j}\Big)\quad\text{s.t.}\quad A\,n=b,\ \ n\ge10^{-12}
```

```sel
eq = @[n: [5]] +[i] n[i] (mu[i] + log(P n[i] / (+[j] n[j])))
  st A n = b, n >= 1e-12
eq via lbfgs start [0.5, 2.3, 0.3, 0.2, 1.5]
```

```
python examples/files/reforming/run.py          # ~30 s; writes reforming.png
```

<img src="reforming.png" width="860" alt="Moles of CH4, H2O, CO, CO2 and H2 at equilibrium from 700 to 1300 K, at 1 and 20 atm: SEL's minima as dots on the equilibrium-constant curves.">

| moles at 1000 K | CH₄ | H₂O | CO | CO₂ | H₂ |
| --- | --- | --- | --- | --- | --- |
| 1 atm | 0.0145 | 1.6125 | 0.5834 | 0.4021 | 3.3585 |
| 20 atm | 0.4530 | 2.1211 | 0.2151 | 0.3319 | 1.9729 |

Heat drives the reforming on and pressure holds it back, because the reaction
turns two molecules into four.

**What is checked** (`run.py`, pinned in `tests/test_reforming.py`):

- All 26 compositions match the textbook route to 5e-5 mol. `reference.py`
  writes out the two reactions, turns their free energies into equilibrium
  constants and finds the extents with scipy. It shares only the
  thermodynamic coefficients with the program.
- Carbon, hydrogen and oxygen balance to 1e-6 mol.
- Methane falls with temperature and rises with pressure, as Le Chatelier's
  principle says.
- With the pressure removed from the program, the 20 atm answer is wrong by
  more than 0.3 mol, so the comparison can fail.

The thermodynamic data are the NASA polynomials of
[GRI-Mech 3.0](http://combustion.berkeley.edu/gri-mech/version30/text30.html).

**What is left out:** real-gas effects, solid carbon, and how fast any of this
happens. Equilibrium says where the gas ends up, not when. A real reformer at
low steam can deposit carbon, which this model cannot show.
