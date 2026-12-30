# The orbitals of an artificial atom

A quantum dot is an electron in a (roughly harmonic) trap — an atom built
inside a semiconductor, with s, p and d shells like any other atom. Each
orbital is a selection over a function of **three** variables: the
lowest-energy normalised wavefunction orthogonal to the states below it.

```math
\begin{aligned}
\min_{u}\ &\int_{[-4,4]^3}\Big(\tfrac12|\nabla u|^2+\tfrac12 r^2u^2\Big)\quad\text{s.t.}\quad\int u^2=1,\quad\int u\,\varphi=0\ \text{ for every }\varphi\text{ listed} \\
u_s&:\ \text{none} \\
u_p&:\ u_s,\ x\,u_s,\ y\,u_s \\
u_d&:\ u_s,\ x\,u_s,\ y\,u_s,\ x^2u_s,\ y^2u_s,\ u_p,\ x\,u_p,\ y\,u_p,\ z\,u_p
\end{aligned}
```

```
p2 = @[up: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] up(x, y, z))^2 + ('[y] up(x, y, z))^2 + ('[z] up(x, y, z))^2)
     + V(x, y, z) up(x, y, z)^2)
  st int[...] up^2 = 1,  int[...] up us = 0,
     int[...] up x us = 0,  int[...] up y us = 0
p2 via eigen disc up: cheb(16, 16, 16) quad 20
```

```
python examples/files/orbitals/run.py          # about a minute; writes orbitals.png
```

<img src="orbitals.png" width="920" alt="The 1s, 2p and 3d electron clouds of a harmonic trap, each drawn as 16,000 samples from its own probability density, sign-coloured">

The picture is not an artist's impression: each cloud is 16,000 draws from
the solved orbital's own |psi|^2, coloured by the sign of psi — the
probability density, shown as probability.

* **4,096 Chebyshev coefficients per orbital** (`cheb(16, 16, 16)`),
  solved `via eigen`: the global optimum of the discretised problem, with no
  starting guess. The witness objective *is* the energy level.
* **Exact answers.** The trap's shells are E = 3/2, 5/2, 7/2 with
  Gaussian-times-polynomial orbitals; the solved energies match to 5e-5
  and the wavefunctions pointwise to 1e-3.
* **Degeneracy is settled by constraints.** The p shell has three states of
  equal energy and the d shell six, so "the lowest state above 1s" has no
  single answer. Ruling out the others leaves one: in this trap they are
  `x us`, `y us`, `x^2 us` and so on, built from orbitals already solved.

For the same physics in one dimension — with the double-well tunnelling
story — see [`examples/files/schrodinger/`](../schrodinger/README.md).
