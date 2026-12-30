# A neutron on a mirror: gravity's quantum states, in micrometres

Drop an ultracold neutron onto a horizontal mirror and it cannot sit
still: it occupies discrete bouncing states in the Earth's gravitational
field, with energies in pico-electronvolts and wavefunctions tens of
micrometres tall — quantum mechanics at a scale you could almost see.
The ILL experiment (Nesvizhevsky et al., Nature 415, 297 (2002)) saw the
neutron flux through a mirror–absorber slit switch on near 15 µm, the
size of the ground state.

```math
\min_{a_n} \int_0^{Z_m}\Big(\tfrac12u_n'(z)^2+z\,u_n(z)^2\Big)dz\quad\text{s.t.}\quad\int_0^{Z_m} u_n^2=1,\ \int_0^{Z_m}u_n\,u_j=0\ (j\lt n),\qquad u_n(z)=\frac{z\,(Z_m-z)\,a_n(z)}{49},\quad n=1,2,3
```

where $a_n$ are the zeros of the Airy function — the linear-potential
Schrödinger problem is Airy's equation, so the solve has an exact
yardstick to ten digits. One unit of $z$ is
$(\hbar^2/m^2g)^{1/3}=7.40$ µm.

```math
\begin{aligned}
\mathrm{n2}=\arg\min_{a_2}\ &\int_0^{Z_m}\Big(\tfrac12\,\mathrm{dbz}(a_2)(z)^2+z\,\mathrm{bz}(a_2)(z)^2\Big)\,dz \\
\text{s.t.}\quad&\int_0^{Z_m}\mathrm{bz}(a_2)(z)^2\,dz=1,\qquad\int_0^{Z_m}\mathrm{bz}(a_2)(z)\,\mathrm{bz}(a_1)(z)\,dz=0
\end{aligned}
```

```sel
n2 = @[a2: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a2)(z)^2 + z * bz(a2)(z)^2)
  st int[z: 0.0..Zm] bz(a2)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a2)(z) * bz(a1)(z) = 0
n2 via newton disc a2: cheb(48) quad 80 start a2: b2s
```

```
python examples/files/qbounce/run.py          # ~15 s; writes qbounce.png
```

<img src="qbounce.png" width="760" alt="The three lowest neutron bouncing states drawn at their true scale in micrometres, each at its energy expressed as the classical turning height 13.7, 24.0 and 32.4 micrometres, with the classical turning line dashed.">

**What is checked** (`run.py`, pinned in `tests/test_qbounce.py`):

- The three eigenvalues equal the Airy zeros over $2^{1/3}$ to
  **ten digits** (max error 2.4e-11), witnesses converged.
- The length unit comes out of CODATA inputs at 7.394 µm, and the
  classical turning heights are 13.72, 23.99 and 32.40 µm — the ground
  state's 13.7 µm is the scale the ILL experiment measured, and its
  energy is 1.41 peV.
- Each wavefunction leaks past its classical turning height and dies
  under it — visible in the picture, where each state crosses the
  dashed classical line.
