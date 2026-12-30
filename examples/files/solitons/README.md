# Solitons: a kink, a Higgs vortex, a monopole and a Skyrmion

Some fields cannot relax to the vacuum, because their boundary values are
knotted. What they settle into is a soliton: a lump with a definite energy.
Each one here is the least-energy field with its topology, so each is one
selection. This is classical field theory, with no quantum corrections.

These come from high energy physics. The monopole appears in grand unified
theories, the vortex is a model of a cosmic string, the Skyrmion is a model
of the proton and neutron, and the kink is the simplest domain wall. The same
mathematics turns up in condensed matter.

```math
\begin{aligned}
\mathrm{vortex}:\quad\min_{g,\,h}\ &2\pi\int_0^{X_v}\Big(\tfrac{a'^2}{2r^2}+\tfrac12f'^2+\tfrac{f^2(1-a)^2}{2r^2}+\tfrac18(f^2-1)^2\Big)\,r\,dr,\qquad X_v=14 \\
&f=\tfrac{r}{X_v}+r\,(X_v-r)\,g(r),\qquad a=\big(\tfrac{r}{X_v}\big)^2+r^2\,(X_v-r)\,h(r)
\end{aligned}
```

That is the Abelian Higgs (Nielsen–Olesen) vortex at critical coupling: a
tube of magnetic flux trapped by the Higgs field $f$, the same mathematics
as a flux line in a superconductor. Its energy is exactly $\pi$ because of
Bogomolny's bound, so the solve has an exact yardstick.

```math
\begin{aligned}
\mathrm{vortex}&=\arg\min_{g,\,h}\ 2\pi\int_0^{X_v}\Big(\frac{a'(r)^2}{2r}+\frac{r\,f'(r)^2}{2}+\frac{f(r)^2\,(1-a(r))^2}{2r}+0.125\,r\,\big(f(r)^2-1\big)^2\Big)\,dr \\
f(r)&=\frac{r}{X_v}+r\,(X_v-r)\,g(r),\qquad a(r)=\Big(\frac{r}{X_v}\Big)^2+r^2\,(X_v-r)\,h(r)
\end{aligned}
```

```sel
vortex = @[g: R -> R, h: R -> R] 2 pi * int[r: 0.0..Xv] (0.5 da(r)^2 / r + 0.5 r df(r)^2 + 0.5 f(r)^2 (1 - a(r))^2 / r + 0.125 r (f(r)^2 - 1)^2)
  where f(r) = r / Xv + r (Xv - r) g(r),
        a(r) = (r / Xv)^2 + r^2 (Xv - r) h(r),
        df(r) = ('[r] f(r)),
        da(r) = ('[r] a(r))
vortex via lbfgs(400) >> newton disc g: cheb(48), h: cheb(48) quad 160
```

```
python examples/files/solitons/run.py          # ~40 s; writes solitons.png
```

<img src="solitons.png" width="860" alt="Four solitons: the kink stepping from -1 to 1, the Higgs vortex with its trapped magnetic field, the BPS monopole's Higgs and gauge profiles, and the Skyrmion profile falling from pi to 0.">

| soliton | energy | compared with |
| --- | --- | --- |
| $\phi^4$ kink | 0.9428090416 | $2\sqrt2/3$, exact |
| Higgs vortex, critical coupling | 3.1415926536 | $\pi$, exact |
| 't Hooft–Polyakov monopole, BPS limit | 12.5663706270 | $4\pi$, exact |
| Skyrmion, massless pions | 1.2314456976 | a scipy boundary-value solve |

The units set the couplings and the vacuum value to 1. The Skyrmion is in
units of its bound, $12\pi^2$.

**What is checked** (`run.py`, pinned in `tests/test_solitons.py`):

- The three exact energies, to a relative 5e-9 and never below the bound
  by more than 1e-10. What is left over comes from ending space at a finite
  distance: it shrinks as `Xk`, `Xv` and `Xm` grow, and not with a finer
  basis.
- The Skyrmion energy, to 1e-7, against scipy's solution of its
  Euler–Lagrange equation.
- The profiles: the kink is $\tanh(x/\sqrt2)$, the monopole is the
  Prasad–Sommerfield solution, and the vortex obeys $B=(1-f^2)/2$, an
  equation the program never mentions.
- Doubling the Higgs self-coupling lifts the vortex energy above 3.3, so
  the $\pi$ is the physics and not the setup.

The vortex's flux quantum and the Skyrmion's baryon number are **not**
checks: the boundary values put them in by hand.
