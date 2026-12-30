# The sel example gallery

[sel](../README.md) is a small language in which optimisation and
machine-learning programs are written the way they are written on paper. A
program states **what** is chosen — `swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2`
selects the motion of a damped pendulum — a separate `via` line
states **how** it is solved, and every answer comes back as a **witness**
that says how it was found and how far to trust it. Functions, arrays,
recurrences, integrals, expectations and neural networks are all the same
calculus, which is why one page holds quantum orbitals, a CT scanner, a
hedging strategy and a transformer. The main README is the language tour;
this page is what it can do.

This whole page is also **[live in the browser](https://tjamescouch.github.io/sellab/examples/viewer/)**: each example's
solved tensors ship as data, and a dependency-free page draws them —
re-window an image, scrub a volume, read a curve off its real axis.

Every example below is a small sel program, a `run.py` that solves it and
checks it against an independent reference (numpy, scipy, closed forms,
RK45, finite differences, a DST spectral solve), and at most one picture,
drawn from the solved program. A folder holds `<name>.sel` (the program),
`run.py` (`setup` / `solve` / `check` / `draw`), `reference.py` with the
single copy of that independent check, `README.md`, and the picture. Click
through for the program and the story.

How fast is it? **[The benchmark](files/benchmark/README.md)** times each
example's SEL solve against its own reference on the same machine, says
which comparisons are fair and why the rest are not, and names the hardware.

Drawing needs matplotlib 3.10 or later: flow, hydrogen and maxwell use its
`berlin` colours.

```
python examples/files/make_images.py        # regenerate every picture and verify each one landed (~9 min)
```

## At a glance

Seventy-five programs in alphabetical order, each checked against an independent
reference. Click any tile for the program and its story; the full gallery,
with the math and the sel for every example, continues below by subject.

<table>
<tr>
<td align="center" width="140"><a href="files/allencahn/README.md"><img src="files/allencahn/allencahn.png" width="130"><br><sub><b>allencahn</b></sub></a></td>
<td align="center" width="140"><a href="files/arbitrage/README.md"><img src="files/arbitrage/arbitrage.png" width="130"><br><sub><b>arbitrage</b></sub></a></td>
<td align="center" width="140"><a href="files/aufbau/README.md"><img src="files/aufbau/aufbau.png" width="130"><br><sub><b>aufbau</b></sub></a></td>
<td align="center" width="140"><a href="files/bec/README.md"><img src="files/bec/bec.png" width="130"><br><sub><b>bec</b></sub></a></td>
<td align="center" width="140"><a href="files/bell/README.md"><img src="files/bell/bell.png" width="130"><br><sub><b>bell</b></sub></a></td>
<td align="center" width="140"><a href="files/bilevel/README.md"><img src="files/bilevel/bilevel.png" width="130"><br><sub><b>bilevel</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/blowup/README.md"><img src="files/blowup/blowup.png" width="130"><br><sub><b>blowup</b></sub></a></td>
<td align="center" width="140"><a href="files/catenoid/README.md"><img src="files/catenoid/catenoid.png" width="130"><br><sub><b>catenoid</b></sub></a></td>
<td align="center" width="140"><a href="files/chirp/README.md"><img src="files/chirp/chirp.png" width="130"><br><sub><b>chirp</b></sub></a></td>
<td align="center" width="140"><a href="files/choreo/README.md"><img src="files/choreo/choreo.png" width="130"><br><sub><b>choreo</b></sub></a></td>
<td align="center" width="140"><a href="files/circuit/README.md"><img src="files/circuit/circuit.png" width="130"><br><sub><b>circuit</b></sub></a></td>
<td align="center" width="140"><a href="files/codec/README.md"><img src="files/codec/codec.png" width="130"><br><sub><b>codec</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/color/README.md"><img src="files/color/color.png" width="130"><br><sub><b>color</b></sub></a></td>
<td align="center" width="140"><a href="files/convection/README.md"><img src="files/convection/convection.png" width="130"><br><sub><b>convection</b></sub></a></td>
<td align="center" width="140"><a href="files/ct/README.md"><img src="files/ct/ct.png" width="130"><br><sub><b>ct</b></sub></a></td>
<td align="center" width="140"><a href="files/curves/README.md"><img src="files/curves/curves.png" width="130"><br><sub><b>curves</b></sub></a></td>
<td align="center" width="140"><a href="files/denoise/README.md"><img src="files/denoise/denoise.png" width="130"><br><sub><b>denoise</b></sub></a></td>
<td align="center" width="140"><a href="files/dicom/README.md"><img src="files/dicom/dicom.png" width="130"><br><sub><b>dicom</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/diffusion/README.md"><img src="files/diffusion/diffusion.png" width="130"><br><sub><b>diffusion</b></sub></a></td>
<td align="center" width="140"><a href="files/dualcontour/README.md"><img src="files/dualcontour/dualcontour.png" width="130"><br><sub><b>dualcontour</b></sub></a></td>
<td align="center" width="140"><a href="files/elastica/README.md"><img src="files/elastica/elastica.png" width="130"><br><sub><b>elastica</b></sub></a></td>
<td align="center" width="140"><a href="files/flow/README.md"><img src="files/flow/flow.png" width="130"><br><sub><b>flow</b></sub></a></td>
<td align="center" width="140"><a href="files/frontier/README.md"><img src="files/frontier/frontier.png" width="130"><br><sub><b>frontier</b></sub></a></td>
<td align="center" width="140"><a href="files/geodesic/README.md"><img src="files/geodesic/geodesic.png" width="130"><br><sub><b>geodesic</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/grpo/README.md"><img src="files/grpo/grpo.png" width="130"><br><sub><b>grpo</b></sub></a></td>
<td align="center" width="140"><a href="files/h2plus/README.md"><img src="files/h2plus/h2plus.png" width="130"><br><sub><b>h2plus</b></sub></a></td>
<td align="center" width="140"><a href="files/heavyfilm/README.md"><img src="files/heavyfilm/heavyfilm.png" width="130"><br><sub><b>heavyfilm</b></sub></a></td>
<td align="center" width="140"><a href="files/helium/README.md"><img src="files/helium/helium.png" width="130"><br><sub><b>helium</b></sub></a></td>
<td align="center" width="140"><a href="files/hello/README.md"><img src="files/hello/hello.png" width="130"><br><sub><b>hello</b></sub></a></td>
<td align="center" width="140"><a href="files/hydrogen/README.md"><img src="files/hydrogen/hydrogen.png" width="130"><br><sub><b>hydrogen</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/kan/README.md"><img src="files/kan/kan.png" width="130"><br><sub><b>kan</b></sub></a></td>
<td align="center" width="140"><a href="files/lqr/README.md"><img src="files/lqr/lqr.png" width="130"><br><sub><b>lqr</b></sub></a></td>
<td align="center" width="140"><a href="files/magnet/README.md"><img src="files/magnet/magnet.png" width="130"><br><sub><b>magnet</b></sub></a></td>
<td align="center" width="140"><a href="files/maxwell/README.md"><img src="files/maxwell/maxwell.png" width="130"><br><sub><b>maxwell</b></sub></a></td>
<td align="center" width="140"><a href="files/merton/README.md"><img src="files/merton/merton.png" width="130"><br><sub><b>merton</b></sub></a></td>
<td align="center" width="140"><a href="files/modern/README.md"><img src="files/modern/modern.png" width="130"><br><sub><b>modern</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/nls3d/README.md"><img src="files/nls3d/nls3d.png" width="130"><br><sub><b>nls3d</b></sub></a></td>
<td align="center" width="140"><a href="files/nosecone/README.md"><img src="files/nosecone/nosecone.png" width="130"><br><sub><b>nosecone</b></sub></a></td>
<td align="center" width="140"><a href="files/nurbs/README.md"><img src="files/nurbs/nurbs.png" width="130"><br><sub><b>nurbs</b></sub></a></td>
<td align="center" width="140"><a href="files/optimizers/README.md"><img src="files/optimizers/optimizers.png" width="130"><br><sub><b>optimizers</b></sub></a></td>
<td align="center" width="140"><a href="files/orbitals/README.md"><img src="files/orbitals/orbitals.png" width="130"><br><sub><b>orbitals</b></sub></a></td>
<td align="center" width="140"><a href="files/overdrive/README.md"><img src="files/overdrive/overdrive.png" width="130"><br><sub><b>overdrive</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/paths/README.md"><img src="files/paths/paths.png" width="130"><br><sub><b>paths</b></sub></a></td>
<td align="center" width="140"><a href="files/pendulum/README.md"><img src="files/pendulum/pendulum.png" width="130"><br><sub><b>pendulum</b></sub></a></td>
<td align="center" width="140"><a href="files/pll/README.md"><img src="files/pll/pll.png" width="130"><br><sub><b>pll</b></sub></a></td>
<td align="center" width="140"><a href="files/qbounce/README.md"><img src="files/qbounce/qbounce.png" width="130"><br><sub><b>qbounce</b></sub></a></td>
<td align="center" width="140"><a href="files/raytrace/README.md"><img src="files/raytrace/raytrace.png" width="130"><br><sub><b>raytrace</b></sub></a></td>
<td align="center" width="140"><a href="files/reforming/README.md"><img src="files/reforming/reforming.png" width="130"><br><sub><b>reforming</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/ring/README.md"><img src="files/ring/ring.png" width="130"><br><sub><b>ring</b></sub></a></td>
<td align="center" width="140"><a href="files/router/README.md"><img src="files/router/router.png" width="130"><br><sub><b>router</b></sub></a></td>
<td align="center" width="140"><a href="files/routes/README.md"><img src="files/routes/routes.png" width="130"><br><sub><b>routes</b></sub></a></td>
<td align="center" width="140"><a href="files/schmitt/README.md"><img src="files/schmitt/schmitt.png" width="130"><br><sub><b>schmitt</b></sub></a></td>
<td align="center" width="140"><a href="files/schrodinger/README.md"><img src="files/schrodinger/schrodinger.png" width="130"><br><sub><b>schrodinger</b></sub></a></td>
<td align="center" width="140"><a href="files/schwarz/README.md"><img src="files/schwarz/schwarz.png" width="130"><br><sub><b>schwarz</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/slowrl/README.md"><img src="files/slowrl/slowrl.png" width="130"><br><sub><b>slowrl</b></sub></a></td>
<td align="center" width="140"><a href="files/soapfilm/README.md"><img src="files/soapfilm/soapfilm.png" width="130"><br><sub><b>soapfilm</b></sub></a></td>
<td align="center" width="140"><a href="files/solitons/README.md"><img src="files/solitons/solitons.png" width="130"><br><sub><b>solitons</b></sub></a></td>
<td align="center" width="140"><a href="files/stokes/README.md"><img src="files/stokes/stokes.png" width="130"><br><sub><b>stokes</b></sub></a></td>
<td align="center" width="140"><a href="files/stories/README.md"><img src="files/stories/stories.png" width="130"><br><sub><b>stories</b></sub></a></td>
<td align="center" width="140"><a href="files/swarm/README.md"><img src="files/swarm/swarm.png" width="130"><br><sub><b>swarm</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/teapot/README.md"><img src="files/teapot/teapot.png" width="130"><br><sub><b>teapot</b></sub></a></td>
<td align="center" width="140"><a href="files/thinfilm/README.md"><img src="files/thinfilm/thinfilm.png" width="130"><br><sub><b>thinfilm</b></sub></a></td>
<td align="center" width="140"><a href="files/tline/README.md"><img src="files/tline/tline.png" width="130"><br><sub><b>tline</b></sub></a></td>
<td align="center" width="140"><a href="files/transformer/README.md"><img src="files/transformer/transformer.png" width="130"><br><sub><b>transformer</b></sub></a></td>
<td align="center" width="140"><a href="files/transport/README.md"><img src="files/transport/transport.png" width="130"><br><sub><b>transport</b></sub></a></td>
<td align="center" width="140"><a href="files/trefoil/README.md"><img src="files/trefoil/trefoil.png" width="130"><br><sub><b>trefoil</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/tsp/README.md"><img src="files/tsp/tsp.png" width="130"><br><sub><b>tsp</b></sub></a></td>
<td align="center" width="140"><a href="files/tunneling/README.md"><img src="files/tunneling/tunneling.png" width="130"><br><sub><b>tunneling</b></sub></a></td>
<td align="center" width="140"><a href="files/turing/README.md"><img src="files/turing/turing.png" width="130"><br><sub><b>turing</b></sub></a></td>
<td align="center" width="140"><a href="files/video/README.md"><img src="files/video/video.png" width="130"><br><sub><b>video</b></sub></a></td>
<td align="center" width="140"><a href="files/vortex/README.md"><img src="files/vortex/vortex.png" width="130"><br><sub><b>vortex</b></sub></a></td>
<td align="center" width="140"><a href="files/wells/README.md"><img src="files/wells/wells.png" width="130"><br><sub><b>wells</b></sub></a></td>
</tr>
<tr>
<td align="center" width="140"><a href="files/wiener/README.md"><img src="files/wiener/wiener.png" width="130"><br><sub><b>wiener</b></sub></a></td>
<td align="center" width="140"><a href="files/xray/README.md"><img src="files/xray/xray.png" width="130"><br><sub><b>xray</b></sub></a></td>
<td align="center" width="140"><a href="files/zoo/README.md"><img src="files/zoo/zoo.png" width="130"><br><sub><b>zoo</b></sub></a></td>
</tr>
</table>

Jump to:
[Physics and PDEs](#physics-and-pdes) ·
[Imaging](#imaging) ·
[Geometry and motion](#geometry-and-motion) ·
[Finance and stochastics](#finance-and-stochastics) ·
[Learning](#learning) ·
[Solvers and machinery](#solvers-and-machinery) ·
[Not pictured](#not-pictured)

## Physics and PDEs

<p align="center">
  <a href="files/orbitals/README.md"><img src="files/orbitals/orbitals.png" width="860" alt="The 1s, 2p and 3d electron clouds of an artificial atom"></a><br>
  <b><a href="files/orbitals/README.md">orbitals</a></b> — the s, p and d shells of an artificial atom, each a selection over a function of three variables.<br>Check: the energies match the closed forms to 5e-5; the clouds are draws from each solved orbital's own |ψ|².
</p>

```math
\begin{aligned}
\min_{u}\ &\int_{[-4,4]^3}\Big(\tfrac12|\nabla u|^2+\tfrac12 r^2u^2\Big)\quad\text{s.t.}\quad\int u^2=1,\quad\int u\,\varphi=0\ \text{ for every }\varphi\text{ listed} \\
u_s&:\ \text{none} \\
u_p&:\ u_s,\ x\,u_s,\ y\,u_s \\
u_d&:\ u_s,\ x\,u_s,\ y\,u_s,\ x^2u_s,\ y^2u_s,\ u_p,\ x\,u_p,\ y\,u_p,\ z\,u_p
\end{aligned}
```

```sel
s1 = @[us: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] us(x, y, z))^2 + ('[y] us(x, y, z))^2 + ('[z] us(x, y, z))^2)
     + V(x, y, z) us(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] us(x, y, z)^2 = 1
s1 via newton disc us: cheb(16, 16, 16) quad 20
```

---

<p align="center">
  <a href="files/vortex/README.md"><img src="files/vortex/vortex.png" width="860" alt="Three 3D Navier-Stokes Burgers-Rott vortex regimes: inward-spiraling, axially-stretching streamlines, teal to orange with core speed"></a><br>
  <b><a href="files/vortex/README.md">vortex</a></b> — the Burgers–Rott vortex family of the 3D Navier–Stokes equations, at three viscosities.<br>Check: each circulation profile matches the exact closed form.
</p>

```math
\begin{aligned}
\min_{v}\ &\int_{0.02}^{1}\Big(\tfrac{\gamma}{2}\,r\,\Gamma'(r)+\nu\big(\Gamma''(r)-\tfrac{\Gamma'(r)}{r}\big)\Big)^2dr\qquad\text{(Burgers--Rott: strain against diffusion)} \\
&\Gamma(r)=r^2+r(1-r)\,v(r),\quad\text{so}\quad\Gamma(0)=0,\ \Gamma(1)=1
\end{aligned}
```

```sel
res(v, nu) = int[r: 0.02..1.0] (0.5 * gam * r * gp(r) + nu * (gpp(r) - gp(r) / r))^2
  where g(r)   = r^2 + r * (1.0 - r) * v(r)
        gp(r)  = '[r] g(r)
        gpp(r) = '[r] gp(r)

stretched = @[v: R -> R] res(v, nu_high)
stretched via newton disc v: cheb(16) quad 32
```

---

<p align="center">
  <a href="files/turing/README.md"><img src="files/turing/turing.png" width="760" alt="Gray-Scott Turing patterns forming over time in three regimes"></a><br>
  <b><a href="files/turing/README.md">turing</a></b> — Gray–Scott reaction–diffusion: two coupled recurrences, 3,500 steps as one scan.<br>Check: the scan matches a numpy loop to 4e-15, and the feed/kill rates are recovered to ten digits by differentiating through the rollout.
</p>

```math
\begin{aligned}
U_t&=U_{t-1}+dt\,\big(D_u\,\Delta U_{t-1}-U_{t-1}V_{t-1}^2+f\,(1-U_{t-1})\big),\qquad\Delta U=A\,U+U A \\
V_t&=V_{t-1}+dt\,\big(D_v\,\Delta V_{t-1}+U_{t-1}V_{t-1}^2-(f+k)\,V_{t-1}\big) \\
\mathrm{fit}&=\arg\min_{f,k\ge0}\ \sum_{ij}\Big(\big(U^{f,k}_{W}-U_{T_0+W}\big)_{ij}^2+\big(V^{f,k}_{W}-V_{T_0+W}\big)_{ij}^2\Big),\qquad U^{f,k}_0=U_{T_0},\ \ V^{f,k}_0=V_{T_0}
\end{aligned}
```

```sel
U[t: 0..T] = U[t-1] + dt (Du (A U[t-1] + U[t-1] A) - U[t-1] * V[t-1]^2 + f (1 - U[t-1]))
V[t: 0..T] = V[t-1] + dt (Dv (A V[t-1] + V[t-1] A) + U[t-1] * V[t-1]^2 - (f + k) V[t-1])
```

---

<p align="center">
  <a href="files/flow/README.md"><img src="files/flow/flow.png" width="860" alt="Vorticity of two shear layers at five moments: flat layers, roll-up into four vortices each, pairing, merging, and one vortex of each sign left"></a><br>
  <b><a href="files/flow/README.md">flow</a></b> — 2D Navier–Stokes: two shear layers roll up, pair and merge, 4,000 Runge–Kutta steps as one scan.<br>Check: an independent FFT solver agrees to 3e-4 up to t = 20, the energy balance closes to 2e-6, and the viscosity is recovered to 14 digits by differentiating through 50 steps.
</p>

```math
\omega_t+u\,\omega_x+v\,\omega_y=\nu\,\nabla^2\omega,\qquad-\nabla^2\psi=\omega,\quad u=\psi_y,\ v=-\psi_x;\qquad\min_{z\ge0}\ \sum_{ab}\big(W^{z}-W\big)^2\ \ \text{at }t=T_0{+}L
```

```sel
adv(w) = Qt ((Q (w * S) Dt) * (D w Qt) - (D (w * S) Qt) * (Q w Dt)) Q
W[t: 0..T] = step(W[t-1], g0)
W[0] = Qt w0 Q
```

---

<p align="center">
  <a href="files/convection/README.md"><img src="files/convection/convection.png" width="860" alt="Critical Rayleigh number against wavenumber for three pairs of boundaries, the Nusselt number rising from 1 past Ra 1708, and temperature and streamlines of convection rolls at Ra 2,000 and 10,000"></a><br>
  <b><a href="files/convection/README.md">convection</a></b> — Rayleigh–Bénard: the onset of convection as one eigen solve, and the steady rolls above it as a least-squares solve of the Boussinesq equations.<br>Check: the critical Rayleigh numbers match the textbook to 7 digits and a collocation solve to 1e-6; the rolls' heat transport matches published values to 1e-4 and satisfies the flux identity to 2e-4.
</p>

```math
\frac{1}{\sqrt{Ra(a)}}=\max_{w,\theta}\ \int_0^1 2\,w\,\theta\,dz\quad\text{s.t.}\quad\int_0^1\Big(\tfrac{w''^2}{a^2}+2w'^2+a^2w^2+\theta'^2+a^2\theta^2\Big)dz=1
```

```sel
rigid = @[p1: R -> R, q1: R -> R] -gain(wall(p1), slip(q1)) st loss(wall(p1), slip(q1)) = 1
rigid via eigen disc p1: cheb(16), q1: cheb(16) quad 40
```

---

<p align="center">
  <a href="files/reforming/README.md"><img src="files/reforming/reforming.png" width="860" alt="Equilibrium moles of five gases from 700 to 1300 K at two pressures, dots on curves"></a><br>
  <b><a href="files/reforming/README.md">reforming</a></b> — chemical equilibrium without writing a reaction: methane and steam settle at the composition with the least Gibbs energy.<br>Check: 26 compositions match the equilibrium-constant route to 5e-5 mol, and the atoms balance to 1e-6.
</p>

```math
\min_{n}\ \sum_i n_i\Big(\mu_i+\ln\frac{P\,n_i}{\sum_j n_j}\Big)\quad\text{s.t.}\quad A\,n=b,\ \ n\ge10^{-12}
```

```sel
eq = @[n: [5]] +[i] n[i] (mu[i] + log(P n[i] / (+[j] n[j])))
  st A n = b, n >= 1e-12
eq via lbfgs start [0.5, 2.3, 0.3, 0.2, 1.5]
```

---

<p align="center">
  <a href="files/ring/README.md"><img src="files/ring/ring.png" width="860" alt="Sixteen sites in a circle coloured by the lowest state, beside all sixteen energies"></a><br>
  <b><a href="files/ring/README.md">ring</a></b> — sixteen coupled sites in a circle: the state of least energy, and every other level, from one eigen solve.<br>Check: the matrix written out by hand, and numpy's eigenvalues to 1e-12.
</p>

```math
\min_{v}\ v^\top K v\quad\text{s.t.}\quad v^\top v = 1
```

```sel
ground = @[v: [n]] v . (K v) st v . v = 1
ground via eigen
```

---

<p align="center">
  <a href="files/maxwell/README.md"><img src="files/maxwell/maxwell.png" width="820" alt="The light cone of a radiating dipole, and its E and B fields"></a><br>
  <b><a href="files/maxwell/README.md">maxwell</a></b> — Maxwell's equations in tensor form: the field of a radiating dipole as one spacetime least-squares selection.<br>Check: the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away.
</p>

```math
\begin{aligned}
\min_{E,\,B}\ &\int_0^{T}\int_{[0,1]^2}\Big[\big(\nabla \cdot E-\rho\big)^2+\big(\partial_tE-\nabla \times B+j\big)^2+\big(\partial_tB+\nabla \times E\big)^2\Big]\,dA\,dt \\
&E=B=0\ \text{at }t=0,\qquad E_x=0\ \text{at }y=0,1,\qquad E_y=0\ \text{at }x=0,1
\end{aligned}
```

```sel
em = @[p: (R, R, R) -> R, q: (R, R, R) -> R, r: (R, R, R) -> R]
  int[t: 0..Tend, x: 0..1, y: 0..1]
    ((gauss(t, x, y) - rho(t, x, y))^2 + (ampx(t, x, y) - jx(t, x, y))^2
     + (ampy(t, x, y))^2 + (faraday(t, x, y))^2)
em via newton disc p: cheb(12, 16, 16) disc q: cheb(12, 16, 16) disc r: cheb(12, 16, 16) quad 22
```

---

<p align="center">
  <a href="files/choreo/README.md"><img src="files/choreo/choreo.png" width="520" alt="The figure-eight"></a><br>
  <b><a href="files/choreo/README.md">choreo</a></b> — three bodies, one curve: the figure-eight as a strict local minimum of the action, seed-selected.<br>Fourier coefficients as unknowns; Newton, integrated without sel, keeps the bodies on the curve to 2e-6.
</p>

```math
\min_{A,B}\ \tfrac{n}{2}\,\overline{|\dot q|^2}+\tfrac{n}{2}\sum_{d=1}^{n-1}\overline{\Big(\big\|q(t)-q(t+\tfrac{2\pi d}{n})\big\|^2+\mathrm{soft}\Big)^{-1/2}},\qquad q(t)=\Big(\sum_k A_k\cos\,(k{+}1)t,\ \sum_k B_k\sin\,(k{+}1)t\Big)
```

```sel
action(A, B) = (n / 2) * mean(dX^2 + dY^2)
             + (n / 2) * (+[d: 1..n-1] mean(gap(d)^(-1/2)))

orbit = @[A: [K], B: [K]] action(A, B)
orbit via lbfgs
```

---

<p align="center">
  <a href="files/soapfilm/README.md"><img src="files/soapfilm/soapfilm.png" width="520" alt="The soap film"></a><br>
  <b><a href="files/soapfilm/README.md">soapfilm</a></b> — the minimal surface pinned to a wavy wire.<br>The whole problem is three lines:
</p>

```math
\min_{v}\ \int_0^1\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = g + x(1-x)\,y(1-y)\,v(x,y)
```

```sel
area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
area via lbfgs(100) >> newton disc v: cheb(14, 12)
```

---

<p align="center">
  <a href="files/schrodinger/README.md"><img src="files/schrodinger/schrodinger.png" width="860" alt="Schrödinger eigenstates in a harmonic and a double well"></a><br>
  <b><a href="files/schrodinger/README.md">schrodinger</a></b> — eigenstates as selections: argmin ⟨ψ|H|ψ⟩ st ‖ψ‖ = 1, excited states by one more constraint.<br>Check: harmonic well exact to 4e-12; the double-well tunnelling pair matches an independent eigensolver.
</p>

```math
\min_{u_n}\ \int_{-6}^{6}\Big(\tfrac12\,u_n'(x)^2+\tfrac12x^2\,u_n(x)^2\Big)\,dx\quad\text{s.t.}\quad\int_{-6}^{6}u_n^2=1,\quad\int_{-6}^{6}u_n\,u_j=0\ \ (j\lt n),\qquad n=0,1,2
```

```sel
h2 = @[u2: R -> R]
  int[x: -6..6] (0.5 dpsi(u2)(x)^2 + Vh(x) u2(x)^2)
  st int[x: -6..6] u2(x)^2 = 1,
     int[x: -6..6] u2(x) u0(x) = 0,
     int[x: -6..6] u2(x) u1(x) = 0
h2 via newton disc u2: cheb(48)
```

---

<p align="center">
  <a href="files/tunneling/README.md"><img src="files/tunneling/tunneling.png" width="860" alt="The double-well tunnelling splitting over the well separation: subtracting the two solved float64 energies dies near 1e-12 and returns the wrong sign, while a boundary-flux expression over the same two witnesses tracks a 40-digit reference down to 2e-17"></a><br>
  <b><a href="files/tunneling/README.md">tunneling</a></b> — a 2×10⁻¹⁷ tunnelling splitting read off float64 witnesses: Herring's boundary-flux formula as one sel expression over the solved pair.<br>Check: matches a 40-digit mpmath diagonalisation to 1 part in 10⁶ at every one of 16 separations (worst 1.0×10⁻⁷) while energy subtraction fails six orders earlier; parity purity, the eigen cross-route and the under-resolved-quadrature refusal are all asserted.
</p>

```math
\Delta E \;=\; \frac{v_0(0)\,v_1'(0)}{2\int_0^{6} v_0\,v_1\,dx}\;\approx\;E_1-E_0,\qquad V(x)=\tfrac18\,(x^2-a^2)^2
```

```sel
split = v0(0.0) * dpsi(v1)(0.0) / (2 * int[x: 0.0..6.0] v0(x) v1(x))
```

---

<p align="center">
  <a href="files/hydrogen/README.md"><img src="files/hydrogen/hydrogen.png" width="860" alt="Left: the 1s and 2s radial densities of hydrogen with the derived constants; right: the response density in a field, a dipole, polarizability 9/2 exactly"></a><br>
  <b><a href="files/hydrogen/README.md">hydrogen</a></b> — the real atom: solve the radial functional, then read off the experiments by unit conversion alone.<br>Check: ionization 13.5983 eV (measured 13.5984), Lyman-α 121.568 nm (121.567), the 21 cm line 1420.5 MHz (1420.4) from the solved density at the proton — and 1418.8 without the electron's anomalous moment, so the line sees QED; polarizability 9/2 a₀³ to 2e-5.
</p>

```math
\mathrm{h1s}:\quad\min_{w_1} \int_0^{R_m}\Big(\tfrac12 u'(r)^2-\frac{u(r)^2}{r}\Big)dr\quad\text{s.t.}\quad\int_0^{R_m}u^2=1,\qquad u(r)=\frac{r\,(R_m-r)\,w_1(r)}{225}
```

```sel
h1s = @[w1: R -> R] int[r: 0.0..Rm] (0.5 * drad(w1)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w1(r)^2)
  st int[r: 0.0..Rm] rad(w1)(r)^2 = 1
h1s via newton disc w1: cheb(56) quad 96 start w1: sk1
```

---

<p align="center">
  <a href="files/aufbau/README.md"><img src="files/aufbau/aufbau.png" width="860" alt="Left: level diagram, Coulomb shells degenerate in l and a screened nucleus splitting them with 4s diving below 3d; right: the solved 3d and 4f orbital clouds"></a><br>
  <b><a href="files/aufbau/README.md">aufbau</a></b> — the shells, and why 4s fills before 3d: one selection per (n, l), orthogonal to the states below; screening breaks the Coulomb degeneracy by penetration.<br>Check: eight Coulomb states land on −1/(2n²) (degenerate to 1e-7); every screened level matches a Richardson-extrapolated FD eigensolver; E(3s)&lt;E(3p)&lt;E(3d) and E(4s)&lt;E(3d) — the aufbau inversion — with every witness certified; twelve rungs solve via eigen (the global optimum, no start), and the three the eigen witness refuses to certify stay iterative — on 3d the refusal is earned, a 2e-4 gap pinned as a check.
</p>

```math
\begin{aligned}
\min_{w}\ &\int_0^{R_m}\Big(\tfrac12u'^2+\frac{l(l+1)}{2r^2}u^2-\frac{Z(r)}{r}u^2\Big)dr\quad\text{s.t.}\quad\int_0^{R_m} u^2=1,\ u\perp\text{same-}l\text{ states below} \\
&u(r)=\frac{r^{l+1}\,(R_m-r)\,w(r)}{n_l},\qquad n_l=\Big(\frac{(l+1)R_m}{l+2}\Big)^{l+1}\frac{R_m}{l+2}
\end{aligned}
```

```sel
z3d = @[x3: R -> R] int[r: 0.0..Rm] (0.5 * d2(x3)(r)^2 + 3.0 * q2(r) * x3(r)^2 - scr(r) * r * q2(r) * x3(r)^2)
  st int[r: 0.0..Rm] r2(x3)(r)^2 = 1
z3d via newton disc x3: cheb(88) quad 150 start x3: y3d
```

---

<p align="center">
  <a href="files/helium/README.md"><img src="files/helium/helium.png" width="860" alt="Left: one electron's radial density against the bare Z=2 and screened Z=27/16 hydrogenic curves; middle: the exchange-symmetric pair density; right: the hydrogen negative ion's diffuse halo"></a><br>
  <b><a href="files/helium/README.md">helium</a></b> — the first unsolvable atom, to 2.7 microhartree: perimetric coordinates turn the three-body triangle into a box and cancel every Coulomb singularity, so the two-electron ground state is one smooth selection — and the same energy density at Z = 1 binds the hydrogen negative ion, which exists through correlation alone.<br>Check: repulsion-off yardstick lands on −Z² = −4 to 1e-6; E = −2.9037217 vs Pekeris −2.903724377, 2.7e-6 ABOVE it — the test asserts the sign, a variational bound sits above exact; ionization 24.5881 eV vs measured 24.5874 (the remainder is mass polarization + relativity + QED); E(H⁻) = −0.527644 between exact −0.527751 and the −0.5 of one bound electron with the other at infinity, affinity 0.7518 eV vs measured 0.7542; exchange symmetry emerges unimposed — and the witness refuses to certify the basis, by name, which is pinned as a check.
</p>

```math
\begin{aligned}
\min_v\ \int_{[0,L]^3}\Big(&\tfrac12\big[r_1r_2r_{12}(\Psi_1^2+\Psi_2^2+2\Psi_u^2)+r_2(r_1^2-r_2^2+r_{12}^2)\Psi_1\Psi_u+r_1(r_2^2-r_1^2+r_{12}^2)\Psi_2\Psi_u\big] \\
&+\big(r_1r_2-Z\,r_{12}(r_1+r_2)\big)\psi^2\Big)\,dx\,dy\,dz\quad\text{s.t.}\quad\int_{[0,L]^3} r_1r_2r_{12}\,\psi^2=1 \\
\psi=e^{-\alpha(x+y+2z)/2}\,v(x,y,z),\ \ &r_1=\tfrac{y+z}{2},\ \ r_2=\tfrac{x+z}{2},\ \ r_{12}=\tfrac{x+y}{2} \\
&\Psi_1=\psi_y+\psi_z-\psi_x,\ \ \Psi_2=\psi_x+\psi_z-\psi_y,\ \ \Psi_u=\psi_x+\psi_y-\psi_z
\end{aligned}
```

```sel
atom = @[v: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(v, al, Z, 1.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(v, al)(x, y, z) = 1
atom via lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one

anion = @[va: (R, R, R) -> R]
  int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] den(va, alb, 1.0, 1.0)(x, y, z)
  st int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] nrm(va, alb)(x, y, z) = 1
anion via lbfgs >> newton disc va: cheb(6, 6, 6) quad 24 start va: one
```

---

<p align="center">
  <a href="files/h2plus/README.md"><img src="files/h2plus/h2plus.png" width="700" alt="The H2+ energy curve over proton separation with the joint minimum circled at R = 1.9972, E = -0.60263"></a><br>
  <b><a href="files/h2plus/README.md">h2plus</a></b> — the simplest molecule: the proton separation is an unknown of the same selection as the wavefunction, so one solve returns the bond, no scan.<br>Check: lands on the exact Born–Oppenheimer equilibrium (E to 2e-5, R to 3e-6 measured); bond 1.0569 Å, well depth 2.793 eV; the clamped curve's curvature gives 2322 cm⁻¹ vs the measured ω_e = 2321.7.
</p>

```math
\begin{aligned}
\min_{v,\,R}\ &\frac{2}{R^2}\int_1^{12}\!\int_{-1}^{1}\big((x^2{-}1)\psi_x^2+(1{-}e^2)\psi_e^2\big)\,de\,dx-\frac{4}{R}\int_1^{12}\!\int_{-1}^{1} x\,\psi^2\,de\,dx+\frac1R \\
\text{s.t.}\ &\int_1^{12}\!\int_{-1}^{1}(x^2{-}e^2)\,\psi^2\,de\,dx=1,\qquad\psi(x,e)=e^{-(0.9+0.26R)(x-1)}\,v(x,e)
\end{aligned}
```

```sel
bond = @[v: (R, R) -> R, Rb: R] U(v, 0.9 + 0.26 * Rb, Rb)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(v, 0.9 + 0.26 * Rb)(x, e)^2 = 1
bond via newton disc v: cheb(14, 10) quad 40 start v: one start Rb: 2.5
```

---

<p align="center">
  <a href="files/qbounce/README.md"><img src="files/qbounce/qbounce.png" width="700" alt="The three lowest bouncing states of a neutron on a mirror under gravity, drawn in micrometres against the classical turning line"></a><br>
  <b><a href="files/qbounce/README.md">qbounce</a></b> — a neutron bouncing on a mirror under gravity: quantum states tens of micrometres tall, the system the ILL experiment measured.<br>Check: the eigenvalues equal Airy zeros / 2^⅓ to ten digits; the CODATA conversion puts the ground state at 13.7 µm and 1.41 peV.
</p>

```math
\min_{a_n} \int_0^{Z_m}\Big(\tfrac12u_n'(z)^2+z\,u_n(z)^2\Big)dz\quad\text{s.t.}\quad\int_0^{Z_m} u_n^2=1,\ \int_0^{Z_m}u_n\,u_j=0\ (j\lt n),\qquad u_n(z)=\frac{z\,(Z_m-z)\,a_n(z)}{49},\quad n=1,2,3
```

```sel
n2 = @[a2: R -> R] int[z: 0.0..Zm] (0.5 * dbz(a2)(z)^2 + z * bz(a2)(z)^2)
  st int[z: 0.0..Zm] bz(a2)(z)^2 = 1,
     int[z: 0.0..Zm] bz(a2)(z) * bz(a1)(z) = 0
n2 via newton disc a2: cheb(48) quad 80 start a2: b2s
```

---

<p align="center">
  <a href="files/solitons/README.md"><img src="files/solitons/solitons.png" width="860" alt="A kink, a Higgs vortex, a BPS monopole and a Skyrmion, each with its solved energy"></a><br>
  <b><a href="files/solitons/README.md">solitons</a></b> — four solitons from high energy physics, solved as classical fields, each the least-energy field with its topology: a domain wall, a flux tube, a magnetic monopole and a Skyrmion.<br>Check: the first three equal their exact energies 2√2/3, π and 4π to 5e-9, and the Skyrmion matches a scipy boundary-value solve.
</p>

```math
\begin{aligned}
\mathrm{vortex}:\quad\min_{g,\,h}\ &2\pi\int_0^{X_v}\Big(\tfrac{a'^2}{2r^2}+\tfrac12f'^2+\tfrac{f^2(1-a)^2}{2r^2}+\tfrac18(f^2-1)^2\Big)\,r\,dr,\qquad X_v=14 \\
&f=\tfrac{r}{X_v}+r\,(X_v-r)\,g(r),\qquad a=\big(\tfrac{r}{X_v}\big)^2+r^2\,(X_v-r)\,h(r)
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

---

<p align="center">
  <a href="files/bell/README.md"><img src="files/bell/bell.png" width="820" alt="Uniform vs centre-loaded string: mass densities, solved eigenmodes, and the pluck spectra stretching from the harmonic 1:2:3 to the bell-like 1:2.30:3.58"></a><br>
  <b><a href="files/bell/README.md">bell</a></b> — the bead-loaded string: three eigenmodes by deflation, the witness objective is ½ω², and the solved spectrum is synthesised into sound (<a href="files/bell/bell.wav">bell.wav</a>).<br>Check: frequencies match a finite-difference Sturm–Liouville solve to 1e-4, the uniform string lands on 1:2:3 to 1e-6, the loaded one on the inharmonic 1:2.3049:3.5818, and the note's FFT peaks sit at f₀ times those ratios.
</p>

```math
\min_{v_k}\ \int_0^1\tfrac12\,u_k'(x)^2\,dx\quad\text{s.t.}\quad\int_0^1\rho\,u_k^2=1,\ \ \int_0^1\rho\,u_k u_j=0\ (j\lt k),\qquad\rho(x)=1-\beta\cos 2\pi x,\ \ u_k(x)=x(1-x)\,v_k(x),\qquad k=1,2,3
```

```sel
m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40
```

---

<p align="center">
  <a href="files/blowup/README.md"><img src="files/blowup/blowup.png" width="860" alt="Three discrete self-similar blow-up modes and eigenvalues, the finite-time collapse, and the space-time singularity cone"></a><br>
  <b><a href="files/blowup/README.md">blowup</a></b> — finite-time blow-up of u<sub>t</sub> = u<sub>xx</sub> + u³: profile and quantized eigenvalue solved jointly.<br>Check: every mode matches RK45 shooting (the bell to 7e-13).
</p>

```math
\begin{aligned}
\min_{v,\,\lambda}\ &\int_0^{L}\big(F''(y)-\tfrac{y}{2}F'(y)-\lambda F(y)+F(y)^3\big)^2\,dy,\qquad F(y)=\big(1-\tfrac{y^2}{L^2}\big)\big(1.2+y^2v(y)\big),\ \text{so }F(0)=1.2,\ F(L)=0 \\
&\text{three branches:}\quad F(2.5)\le-0.5,\qquad0.2\le\lambda\le1.6,\qquad\lambda\ge1.8
\end{aligned}
```

```sel
mode0 = @[v: R -> R, lam: R] res(v, lam)
  st (1.0 - (2.5 / L)^2) * (A + 2.5^2 * v(2.5)) <= -0.5
mode1 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 0.2, lam <= 1.6
mode2 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 1.8
mode0 via newton disc v: cheb(20) quad 40 start lam: -0.4
```

---

<p align="center">
  <a href="files/nls3d/README.md"><img src="files/nls3d/nls3d.png" width="860" alt="Three branches of the 3D NLS self-similar collapse profile with their nonlinear eigenvalues, and the physical-space wave collapse"></a><br>
  <b><a href="files/nls3d/README.md">nls3d</a></b> — 3D supercritical NLS collapse: the complex profile and both nonlinear eigenvalues in one selection, three branches from three starts.<br>Check: each branch is confirmed by independent RK45 shooting (to 2.8e-8).
</p>

```math
\begin{aligned}
\min_{f,\,g,\,A,\,b}\ &\int_{0.05}^{L}y^2\,\Big|U''+\tfrac{2}{y}U'-U+|U|^2U+i\,b\,(U+y\,U')\Big|^2dy+10\,\Big[\big(L\,u'+u-\tfrac wb\big)^2+\big(L\,w'+w+\tfrac ub\big)^2\Big]_{y=L} \\
&U=u+iw,\qquad u=\frac{A}{1+y^2/4}+\frac{y^2}{L^2}f(y),\qquad w=\frac{y^2}{L^2}g(y)
\end{aligned}
```

```sel
nls3d = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d via newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

nls3d_far = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d_far via lbfgs >> newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0
```

---

<p align="center">
  <a href="files/stokes/README.md"><img src="files/stokes/stokes.png" width="520" alt="Stokes flow"></a><br>
  <b><a href="files/stokes/README.md">stokes</a></b> — least dissipation <code>st div(u) = 0</code>: a constraint on a continuum.<br>Check: exact to 2e-9.
</p>

```math
\begin{aligned}
\min_{v}\ &\int_0^1\int_0^1\Big(\tfrac12\,\lVert\nabla u\rVert^2 - f\cdot u\Big)\,dx\,dy\quad\text{s.t.}\quad \nabla\cdot u = 0 \\
&u(x,y)=x(1-x)\,y(1-y)\,v(x,y),\quad\text{so}\quad u=0\text{ on the walls}
\end{aligned}
```

```sel
stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u1(x, y))^2 + ('[y] u1(x, y))^2 + ('[x] u2(x, y))^2 + ('[y] u2(x, y))^2)
     - f1(x, y) u1(x, y) - f2(x, y) u2(x, y))
  st div(u)(x, y) = 0
stokes via newton disc v: cheb(14, 12)
```

---

<p align="center">
  <a href="files/trefoil/README.md"><img src="files/trefoil/trefoil.png" width="520" alt="The charged trefoil"></a><br>
  <b><a href="files/trefoil/README.md">trefoil</a></b> — the potential of a charged knot: 3-D Poisson as an energy argmin.<br>Check: a DST spectral solve.
</p>

```math
\min_{u}\ \int_{[0,1]^3}\Big(\tfrac12|\nabla u|^2-\rho\,u\Big),\quad u|_{\partial}=0,\qquad\rho=\tfrac1M\sum_k e^{-\|x-c_k\|^2/2s^2}\ \ \text{(}c_k\text{ on a trefoil knot)}
```

```sel
field = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - rho(x, y, z) u(x, y, z))
  where u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
field via newton disc w: cheb(12, 12, 12) quad 32
```

---

<p align="center">
  <a href="files/pendulum/README.md"><img src="files/pendulum/pendulum.png" width="520" alt="Pendulum phase portrait"></a><br>
  <b><a href="files/pendulum/README.md">pendulum</a></b> — an ODE as an argmin.<br>Check: RK45 dots on every curve.
</p>

```math
\min_{\theta}\ \int_0^{20}\big(\theta''(t) + c\,\theta'(t) + \sin\theta(t)\big)^2\,dt,\qquad \theta(0)=\theta_0,\ \ \theta'(0)=0
```

```sel
swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2
          st  th(0) = th0,  th'(0) = 0
swing via lsq disc th: cheb(48)
```

## Imaging

<p align="center">
  <a href="files/raytrace/README.md"><img src="files/raytrace/raytrace.png" width="860" alt="The picture of a ball, the start, the fit, and a side view of balls that all fill the same cone"></a><br>
  <b><a href="files/raytrace/README.md">raytrace</a></b> — a ray tracer run backwards: from the pixels to the ball's centre, radius and colour, and what a picture cannot say about distance.<br>Check: a separate renderer in numpy; all seven numbers to 1e-6.
</p>

```math
\min_{c,\,r,\,a}\ \sum_{k\in\{\mathrm{red},\,\mathrm{green},\,\mathrm{blue}\}}\big\lVert k-\mathrm{shade}(c,\,r,\,a_k,\,\mathrm{sky}_k)\big\rVert^2\quad\text{s.t.}\quad0.15\le r\le1.5,\quad0\le a_k\le1
```

```sel
fit = @[cx, cy, cz, r, cr, cg, cb] ||red - shade(cx, cy, cz, r, cr, sky(0.04, 0.05))||^2
                                 + ||green - shade(cx, cy, cz, r, cg, sky(0.05, 0.07))||^2
                                 + ||blue - shade(cx, cy, cz, r, cb, sky(0.13, 0.16))||^2
  st r >= 0.15, r <= 1.5, cr >= 0, cr <= 1, cg >= 0, cg <= 1, cb >= 0, cb <= 1
```

---

<p align="center">
  <a href="files/magnet/README.md"><img src="files/magnet/magnet.png" width="560" alt="The basins of three magnets under a damped pendulum, interleaved in bands"></a><br>
  <b><a href="files/magnet/README.md">magnet</a></b> — a damped pendulum over three magnets, released at rest from every pixel: the colour is the magnet it ends over. No selection, four recurrences stepped 1,500 times for 409,600 starting points.<br>Check: the same scheme in numpy agrees to 5e-10; the picture mirrors exactly; adaptive Runge-Kutta ends over the same magnet from 199 of 200 sampled points.
</p>

```math
\ddot{\mathbf r} = \sum_{m=1}^{3} \frac{\mathbf r_m - \mathbf r}{\left(|\mathbf r_m - \mathbf r|^2 + h^2\right)^{3/2}} - k\,\mathbf r - b\,\dot{\mathbf r}
```

```sel
VX[t: 0..T] = VX[t-1] + dt fx(X[t-1], Y[t-1], VX[t-1])
X[t: 0..T]  = X[t-1] + dt (VX[t-1] + dt fx(X[t-1], Y[t-1], VX[t-1]))
```

---

<p align="center">
  <a href="files/thinfilm/README.md"><img src="files/thinfilm/thinfilm.png" width="560" alt="A soap film in white light, black at the top, then white, amber, purple, blue and pastel bands"></a><br>
  <b><a href="files/thinfilm/README.md">thinfilm</a></b> — the colours of a soap film in white light: the reflectance of the film at 36 wavelengths for every pixel, then the eye. No selection, the physics as written.<br>Check: numpy gives the same thickness and colours to 2.6e-13; a film under 5 nm is black; green reflects most at a quarter wave, 103 nm.
</p>

```math
R(\lambda, d) = \frac{F \sin^2\delta}{1 + F \sin^2\delta},\qquad \delta = \frac{2\pi\, n_f\, d}{\lambda},\qquad F = \frac{4 r_0}{(1 - r_0)^2},\quad r_0 = \left(\frac{n_f-1}{n_f+1}\right)^2
```

```sel
refl[i: 0..n-1, j: 0..n-1, w: 0..W-1] = F s / (1.0 + F s)
  where s = sin(2.0 pi nf d[i, j] / lam[w])^2
```

---

<p align="center">
  <a href="files/ct/README.md"><img src="files/ct/ct.png" width="640" alt="Phantom, sinogram, and four CT reconstructions: backprojection, FBP, ridge, and nonnegative TV"></a><br>
  <b><a href="files/ct/README.md">ct</a></b> — computed tomography: Beer–Lambert, the Radon transform, filtered backprojection, and the argmin that replaces it.<br>Check: every route matches an independent NumPy/SciPy reference, and nonnegative TV halves the RMSE.
</p>

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

```sel
ridge = @[x: [m, m]]      fid(x) + 0.5 l2 sum(x^2)
tvct  = @[x: [m, m] >= 0] fid(x) + ltv tv(x)
```

---

<p align="center">
  <a href="files/dicom/README.md"><img src="files/dicom/dicom.png" width="640" alt="A real DICOM CT slice and three reconstructions of it, shown in a wide and a soft-tissue window"></a><br>
  <b><a href="files/dicom/README.md">dicom</a></b> — the ct program, byte for byte, on a real DICOM slice, virtually re-scanned with Poisson noise (research demo, not clinical).<br>Check: FBP and ridge match the references to 1e-10, TV matches scipy and reads 36 HU against FBP's 61.
</p>

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

```sel
tvct    = @[x: [m, m] >= 0] fid(x) + ltv tv(x)
tvct  via lbfgs
```

---

<p align="center">
  <a href="files/xray/README.md"><img src="files/xray/xray.png" width="860" alt="Left: a 120 kVp X-ray spectrum and two recoveries that agree on the continuum but disagree strongly about the tungsten K lines; right: 23 transmission readings and the fit with the first half-value layer marked"></a><br>
  <b><a href="files/xray/README.md">xray</a></b> — X-ray spectrometry by attenuation: recover a 120 kVp tube spectrum from 23 transmission readings (NIST attenuation tables), and check what the data does <i>not</i> determine.<br>Check: at two smoothing weights the fits both sit inside the 0.3% noise and both recover HVL₁/HVL₂ and mean energy to 0.5%/1%/0.5% — while the recovered K-line share swings 0.26 → 0.08 (truth 0.10): beam quality is identifiable, the lines are not, and the spread is pinned in the test.
</p>

```math
\min_{p,\,b}\ \frac1{23}\Big[\frac{1}{\sigma^2}\sum_m\Big(\frac{\hat T_m(S)-T_m}{T_m}\Big)^2+\lambda\,\|D_2\,p\|^2\Big]\quad\text{s.t.}\quad\textstyle\sum_k E_k S_k/2000=1,\qquad S_k=\mathrm{kram}_k\,p_k^2+b^2\,\mathrm{lines}_k
```

```sel
fit = @[p: [K], b: R]
  ((sum(((pa / pa[0] - mA) / mA)^2) + sum(((pc / pc[0] - mC) / mC)^2)) / sg^2
    + lam * sum((D2 p)^2)) / 23.0
  st +[k] Ev[k] * sp[k] / 2000.0 = 1.0
  where sp = kram * p^2 + b^2 * lines,
        pa = KA sp,
        pc = KC sp
```

---

<p align="center">
  <a href="files/denoise/README.md"><img src="files/denoise/denoise.png" width="860" alt="Five variational denoisers on one phantom: Tikhonov blurs, Laplacian rings, TV staircases, Huber-TV smooths, L1-TV shrugs off impulses"></a><br>
  <b><a href="files/denoise/README.md">denoise</a></b> — the denoising family, one line apart; L1 fidelity shrugs off the impulses that pockmark every L2 method.<br>Check: the quadratic two match exact DCT closed forms, the nonlinear three match scipy.
</p>

```math
\begin{aligned}
\min_{u}\ &\tfrac12\|u-y\|^2+\lambda\,R(u),\qquad R\in\big\{\|\nabla u\|^2,\ \|\Delta u\|^2,\ \textstyle\sum|\nabla u|_\epsilon,\ \sum h_\delta(|\nabla u|_\epsilon)\big\};\qquad\min_u\ \textstyle\sum|u-y|_\epsilon+\lambda\sum|\nabla u|_\epsilon \\
&|a|_\epsilon=\sqrt{|a|^2+\epsilon},\qquad h_\delta(s)=\tfrac{s^2}{2\delta}\ \text{ if }s\le\delta,\ \text{ else }s-\tfrac\delta2\qquad\text{(}\lambda\text{ is set for each)}
\end{aligned}
```

```sel
tikhonov = @[u: [N, N]] fid2(u) + lam_h1 * sum(g2(u))
tv       = @[u: [N, N]] fid2(u) + lam_tv * sum(sqrt(g2(u) + eps))
l1_tv    = @[u: [N, N]] fid1(u) + lam_l1 * sum(sqrt(g2(u) + eps))
```

---

<p align="center">
  <a href="files/color/README.md"><img src="files/color/color.png" width="860" alt="The three color-matching lobes, and three reconstructed reflectance spectra sitting on their closed-form smoothest metamers"></a><br>
  <b><a href="files/color/README.md">color</a></b> — spectral upsampling for rendering: the smoothest reflectance in [0, 1] whose three tristimulus integrals land on a target color.<br>Check: each spectrum matches the closed-form QP (R'' spanned by the lobes) to ~4e-6, energy to six decimals.
</p>

```math
\min_{R}\ \int_0^1 R'(t)^2\,dt\quad\text{s.t.}\quad \int \bar x R = X,\ \int \bar y R = Y,\ \int \bar z R = Z,\quad 0 \le R \le 1
```

```sel
upsample = @[R: R -> R]
  int[t: 0..1] R'(t)^2
  st int[t: 0..1] cmf_x(t) * R(t) = Xt,
     int[t: 0..1] cmf_y(t) * R(t) = Yt,
     int[t: 0..1] cmf_z(t) * R(t) = Zt,
     R(t) >= 0,
     R(t) <= 1

upsample via newton disc R: cheb(24) quad 40
```

## Geometry and motion

<p align="center">
  <a href="files/teapot/README.md"><img src="files/teapot/teapot.png" width="860" alt="A glazed brown teapot on a grey floor with a soft shadow, its normals, and its light"></a><br>
  <b><a href="files/teapot/README.md">teapot</a></b> — a teapot with no mesh: distance formulas welded by a soft minimum, and the renderer is sel too.<br>Check: 1,500 rays against a brute-force tracer in numpy, and normals against finite differences.
</p>

```math
\mathrm{smin}_k(a,b)=\min(a,b)-\frac{\max(k-|a-b|,0)^2}{4k},\qquad t_{j}=t_{j-1}+0.9\,d(o+t_{j-1}r)
```

```sel
smin(a, b, k) = min(a, b) - max(k - abs(a - b), 0.0)^2 / (4.0 * k)
T[k: 0..200] = T[k-1] + 0.9 * scene(o[0] + T[k-1] * dx, o[1] + T[k-1] * dy, o[2] + T[k-1] * dz)
```

---

<p align="center">
  <a href="files/nurbs/README.md"><img src="files/nurbs/nurbs.png" width="860" alt="Bicubic rational NURBS calla lily fit beside its solved weighted control net"></a><br>
  <b><a href="files/nurbs/README.md">nurbs</a></b> — rational NURBS surface fitting in one argmin: optimise a 7x6 bicubic control net and its rational weights jointly through Cox–de Boor to fit a blooming calla lily, cutting MSE 38x over uniform B-spline weights.<br>Check: independent numpy Cox–de Boor verifies partition of unity, clamped corners and convex hull; linear least squares matches the B-spline solve to 1e-6; scipy L-BFGS-B matches the rational NURBS net and weights to 1e-4.
</p>

```math
S(u,v) = \frac{\sum_{i,j} N_{i,3}(u)\,N_{j,3}(v)\,W_{i,j}\,P_{i,j}}{\sum_{i,j} N_{i,3}(u)\,N_{j,3}(v)\,W_{i,j}},\qquad \min_{P,\,\ell}\ \frac{1}{M^2}\sum_{k,l}\|S(u_k,v_l)-T(u_k,v_l)\|^2 + 10^{-4}\sum_{i,j}\ell_{i,j}^2,\quad W_{i,j}=e^{\ell_{i,j}}
```

```sel
nurbs = @[P: [7, 6, 3], lw: [7, 6]] fit_loss(P, exp(lw)) + 1e-4 * sum(lw^2)
nurbs via lbfgs(600) >> newton start P: P0
```

---

<p align="center">
  <a href="files/schwarz/README.md"><img src="files/schwarz/schwarz.png" width="860" alt="Schwarz P and Neovius triply periodic minimal surfaces found by minimising extracted area"></a><br>
  <b><a href="files/schwarz/README.md">schwarz</a></b> — differentiable marching tetrahedra, no lookup table: minimise the area of the extracted surface and triply periodic minimal surfaces come out; two starts find Schwarz P and Neovius.<br>Check: an explicit welded triangulation agrees on the area, P lands on the published 2.345103, and the Euler characteristics give the published genera 3 and 9.
</p>

```math
\min_{a\in\mathbb{R}^5}\ \mathrm{area}\{\,F_P(a) = 0\,\}\qquad\text{(marching-tetrahedra area of the level set)}
```

```sel
FP(a) = sym(1,0,0) + a[0] * sym(1,1,1) + a[1] * sym(2,1,0) + a[2] * sym(3,0,0) + a[3] * sym(2,2,1) + a[4] * sym(3,1,1)
schwarz = @[a: [5]] area(FP(a))
schwarz via lbfgs(200) start a: a0
```

---

<p align="center">
  <a href="files/dualcontour/README.md"><img src="files/dualcontour/dualcontour.png" width="520" alt="Dual contouring of a cube minus a ball, one vertex per cell"></a><br>
  <b><a href="files/dualcontour/README.md">dualcontour</a></b> — an isosurface as one argmin: every cell's vertex is the least-squares point of its crossing-edge tangent planes (dual contouring).<br>Check: every vertex sits on the field's zero set, and the edge-degeneracy sliders are counted, not hidden.
</p>

```math
\min_{v}\ \sum_{\text{cells}}\sum_{e\,\in\,\text{hit edges}}\big(\nabla f(p_e)\cdot(v_c - p_e)\big)^2 + 10^{-3}\lVert v\rVert^2
```

```sel
surface = @[v: [n, n, n, 3]] sum(hit * (r - q)^2) + 0.001 * sum(v^2)
  where r[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * v[i,j,k,d]
surface via lbfgs(300)
```

---

<p align="center">
  <a href="files/transport/README.md"><img src="files/transport/transport.png" width="860" alt="Displacement interpolation carrying @ into lambda"></a><br>
  <b><a href="files/transport/README.md">transport</a></b> — entropic optimal transport by its concave dual: 4,000 duals against a 3.96-million-entry kernel in ~2 s.<br>Check: matches a log-domain Sinkhorn fixed point entrywise.
</p>

```math
\max_{f,\,g}\ f^{ \top}a+g^{ \top}b-\epsilon\sum_{i,j}a_i\,b_j\,e^{(f_i+g_j-c_{ij})/\epsilon},\qquad c_{ij}=\|X_i-Y_j\|^2\quad\text{(entropic optimal transport, dual)}
```

```sel
plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
```

---

<p align="center">
  <a href="files/elastica/README.md"><img src="files/elastica/elastica.png" width="860" alt="The elastica pitchfork, buckled rod shapes, and the energy split at pi squared"></a><br>
  <b><a href="files/elastica/README.md">elastica</a></b> — Euler buckling as a constrained selection: above &lambda;<sub>c</sub> = &pi;&sup2; the straight rod is a constrained saddle, and a cold start walks down to the buckled branch.<br>Check: the exact elliptic pitchfork &radic;&lambda; = 2K(sin &theta;<sub>m</sub>/2), and the closed-form Jacobi profile to 2e-9.
</p>

```math
\min_{\theta}\ \int_0^1\Big(\tfrac12\,\theta'(s)^2 + \lambda\cos\theta(s)\Big)\,ds\qquad \text{s.t.}\ \int_0^1 \sin\theta(s)\,ds = 0
```

```sel
elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)
elastica via newton disc th: cheb(20) quad 48
```

---

<p align="center">
  <a href="files/catenoid/README.md"><img src="files/catenoid/catenoid.png" width="860" alt="Catenoid area against the Goldschmidt landmarks, and the necking cross-sections"></a><br>
  <b><a href="files/catenoid/README.md">catenoid</a></b> — the soap film between two rings, swept across the Goldschmidt exchange to the existence limit; past it the witness refuses the aliased number and names the quadrature.<br>Check: the closed-form area and profile to 1e-4, H<sub>c</sub> = 1.3255, H<sub>g</sub> = 1.0554.
</p>

```math
\min_{v}\ \int_{-1}^{1} 2\pi\,r\,\sqrt{(H/2)^2 + r'^2}\,dt,\qquad r = e^{-\mathrm{softplus}(v)\,(1-t^2)}
```

```sel
catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)
catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
```

---

<p align="center">
  <a href="files/heavyfilm/README.md"><img src="files/heavyfilm/heavyfilm.png" width="860" alt="A soap film sagging under its own weight, and its sag against the load up to the limit"></a><br>
  <b><a href="files/heavyfilm/README.md">heavyfilm</a></b> — a soap film under gravity, loaded until no film can hang; SEL certifies k = 1.99 and refuses 2.00.<br>Check: a closed-form catenary to 1e-10, and an independent triangulated film whose limit is 1.992.
</p>

```math
\min_{v}\ \int_0^1\int_0^1 (1 + k\,u)\,\sqrt{1 + u_x^2 + u_y^2}\;dx\,dy,\qquad u = x(1-x)\,y(1-y)\,v(x,y)
```

```sel
film = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (1 + k u(x, y)) sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
film via newton disc v: cheb(12, 12)
```

---

<p align="center">
  <a href="files/arbitrage/README.md"><img src="files/arbitrage/arbitrage.png" width="860" alt="Four currencies with the profitable trades in red, and profit against the mispricing for SEL and a linear program"></a><br>
  <b><a href="files/arbitrage/README.md">arbitrage</a></b> — free money in a table of currency quotes, or the fair prices that prove there is none.<br>Check: the two selections meet, scipy's linear program agrees, and every round trip is multiplied out in exact fractions.
</p>

```math
\max_{0\le x\le 1}\ \sum_{ij}(G_{ij}-1)\,x_{ij}\ \ \text{s.t.}\ \ \sum_i G_{ij}x_{ij}\ge\sum_i x_{ji}\qquad=\qquad\min_{p\ge 1}\ \sum_{ij}\big(G_{ij}\,p_j-p_i\big)_+
```

```sel
trade = ^[x: [4, 4]] +[i, j] (G[i, j] - 1) x[i, j]
  st o (G * x) - x o >= 0, x >= 0, x <= 1
trade via lbfgs
```

---

<p align="center">
  <a href="files/allencahn/README.md"><img src="files/allencahn/allencahn.png" width="860" alt="The frustrated Allen-Cahn bridge, its conjugate twin, and the wall against the 1D tanh profile"></a><br>
  <b><a href="files/allencahn/README.md">allencahn</a></b> — two phases forced to meet: the bridge is certified positive-definite, and the bare double well's u = 0 saddle is refused by name.<br>Check: the conjugate program agrees to 1e-12, and the wall matches the 1D tanh profile within 10%.
</p>

```math
\min_{v}\ \int_{-1}^{1}\int_{-1}^{1}\Big(\tfrac{\varepsilon^2}{2}|\nabla u|^2 + \tfrac14\,(u^2-1)^2\Big)\,dx\,dy,\qquad u = (x^2{-}y^2) + (1{-}x^2)(1{-}y^2)\,v
```

```sel
ac = @[v: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )
  where u(x, y) = (x^2 - y^2) + (1.0 - x^2) * (1.0 - y^2) * v(x, y)
ac via lbfgs(500) >> newton disc v: cheb(18, 18) quad 28
```

---

<p align="center">
  <a href="files/routes/README.md"><img src="files/routes/routes.png" width="860" alt="Three stable routes around three hills, and the seed that slid out of its class"></a><br>
  <b><a href="files/routes/README.md">routes</a></b> — homotopy classes as starts: one functional, four seeded selections, three stable routes.<br>Check: an independent descent gains less than 6e-3 on each survivor, and the unstable class's escape is pinned, not narrated.
</p>

```math
\min_{h}\ \int_0^1\big(w_\ell + V(x, y(x))\big)\sqrt{1 + y'(x)^2}\,dx,\qquad y = (\text{seed}(x) + h(x))\,x(1-x),\qquad\text{seed}\in\{2.2,\ -2,\ 2.6\sin3\pi x,\ -2.4\sin3\pi x\}
```

```sel
north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

---

<p align="center">
  <a href="files/geodesic/README.md"><img src="files/geodesic/geodesic.png" width="860" alt="Geodesics lensed around a hill, and hyperbolic geodesics on their exact circles"></a><br>
  <b><a href="files/geodesic/README.md">geodesic</a></b> — the metric tensor is the program: a fan of 24 geodesics as one selection; swap one line and the same fan does hyperbolic geometry.<br>Check: scipy's geodesic-ODE solve to 3e-5, and the half-plane's exact circles.
</p>

```math
\begin{aligned}
\min_{p}\ &\sum_{k,t}v_{k,t}^{ \top}\,g(\bar p_{k,t})\,v_{k,t}\quad\text{s.t.}\quad p_{k,0}=\mathit{Pa}_k,\ \ p_{k,T}=\mathit{Pb}_k \\
&v_{k,t}=p_{k,t+1}-p_{k,t},\quad\bar p_{k,t}=\tfrac12(p_{k,t}+p_{k,t+1}),\quad g=I+\nabla h\,\nabla h^{ \top}\ \ \text{(the metric of the surface }z=h(x,y)\text{)}
\end{aligned}
```

```sel
geo = @[p: [K, T1, 2]] +[k] +[t] +[a] +[b] g(mid[k, t])[a, b] v[k, t, a] v[k, t, b]
  st p[k, 0, a] = Pa[k, a], p[k, T, a] = Pb[k, a]
  where mid[k, t] = (p[k, t] + p[k, t+1]) / 2
        v[k, t] = p[k, t+1] - p[k, t]
geo via lbfgs
```

---

<p align="center">
  <a href="files/paths/README.md"><img src="files/paths/paths.png" width="860" alt="Terrain with two walls, the cost-to-goal field from one argmax, and the cells A* and Dijkstra settle"></a><br>
  <b><a href="files/paths/README.md">paths</a></b> — pathfinding as a selection: the cost-to-goal field is one argmax (the LP dual of shortest path), and A*, Dijkstra and a Bellman recurrence are fast ways of reaching it.<br>Check: the recurrence, Dijkstra, scipy's LP solver and A* all agree to 0.0; the argmax lands 5e-5 away.
</p>

```math
V_k(i)=\min\big(V_{k-1}(i),\ c_i+\min_{j\sim i}V_{k-1}(j)\big)\qquad\qquad\max_{v}\ \bar v\quad\text{s.t.}\quad v_i-v_j\le c_i\ \ (j\sim i),\quad v_{\mathrm{goal}}=0
```

```sel
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))
field = @+[u: [n, n]] mean(v)
  st v - up(v) <= c, v - dn(v) <= c, v - lf(v) <= c, v - rt(v) <= c
  where v = u * M
```

---

<p align="center">
  <a href="files/tsp/README.md"><img src="files/tsp/tsp.png" width="860" alt="The elastic ring annealing onto 40 cities, the tour it reads off beside 2-opt's, and a small instance where it misses the brute-force optimum"></a><br>
  <b><a href="files/tsp/README.md">tsp</a></b> — the travelling salesman by annealed elastic net: a continuous relaxation of a combinatorial problem, warm-started through 25 shrinking temperatures.<br>Check: 0.4% from 2-opt's best of 20 on 40 cities; against brute force on ten 8-city instances it finds 4 exact optima and misses by up to 20% — the relaxation is not exact, and the captions say so.
</p>

```math
\min_{y}\ \beta\,\overline{\|y_{j+1}-y_j\|^2}-\alpha\,\overline{\mathrm{lse}_j\big(-\|C_i-y_j\|^2/2\kappa^2\big)},\quad y_M=y_0\qquad\text{(an elastic net pulled onto the cities)}
```

```sel
net = @[y: [M, 2]] b * mean(seg) - a * mean(att)
  where att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))
        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2
```

---

<p align="center">
  <a href="files/curves/README.md"><img src="files/curves/curves.png" width="860" alt="Catenary against a cosh, the Fermat ray pinned to the road, and the brachistochrone against the cycloid"></a><br>
  <b><a href="files/curves/README.md">curves</a></b> — three variational classics, each one argmin over a function unknown.<br>Check: the chain matches the catenary to 1e-8, the bead rides the exact cycloid.
</p>

```math
\min_{y}\ \int_0^1\sqrt{\frac{1+y'^2}{2\,g\,y}}\,dx\qquad\text{(the brachistochrone: fastest descent)}
```

```math
\min_{y}\ \int_0^1 y\,\sqrt{1+y'^2}\,dx\quad\text{s.t.}\quad\int_0^1\sqrt{1+y'^2}\,dx=L\qquad\text{(the hanging chain)}
```

```math
\min_{y\ge 0}\ \int_0^1 n(y)\,\sqrt{1+y'^2}\,dx,\qquad n(h)=e^{\kappa h}\qquad\text{(Fermat: light through a graded medium)}
```

```sel
time = @[v: R -> R] int[x: 0..1] sqrt((1 + yp(x)^2) / (2 * g * y(x)))
  where y(x)  = y0 * (1 - x) + depth * x + x * (1 - x) * v(x)
        yp(x) = (depth - y0) + (1 - 2 * x) * v(x) + x * (1 - x) * v'(x)
time via newton disc v: cheb(12) quad 64
```

---

<p align="center">
  <a href="files/nosecone/README.md"><img src="files/nosecone/nosecone.png" width="840" alt="Newton's minimal-resistance nose cone: the solved body of revolution with its flat nose disk, cross-sections against the exact 1685 curve, and drag bars where the solve ties the exact answer"></a><br>
  <b><a href="files/nosecone/README.md">nosecone</a></b> — the oldest problem in the calculus of variations, with the famous flat-nose shoulder solved as a scalar unknown so the kink is a domain edge, not a feature a polynomial must bend around.<br>Check: drag 0.239558 matches scipy quadrature on Newton's exact parametric curve to 1e-4, the flat-nose radius lands on r0 = 0.2037, the profile hugs the exact curve within 2.4e-6, and the 45° shoulder slope emerges rather than being imposed.
</p>

```math
\begin{aligned}
\min_{q,\,c}\ &r_0^2+\int_0^1\frac{2\,r(s)\,(1-r_0)}{1+\big(y'(s)/(1-r_0)\big)^2}\,ds,\qquad r(s)=r_0+(1-r_0)\,s\quad\text{(Newton's least-resistance nose)} \\
&r_0=\tfrac12(1+\tanh c),\qquad y(s)=H\,(1-s)+s\,(1-s)\,q(s),\quad\text{so}\quad y(0)=H,\ y(1)=0
\end{aligned}
```

```sel
cone = @[q: R -> R, c: R]
  r0^2 + int[s: 0.0..1.0]
    2.0 * (r0 + (1.0 - r0) * s) * (1.0 - r0) / (1.0 + (yp(s) / (1.0 - r0))^2)
  where r0    = 0.5 * (1.0 + tanh(c))
        y(s)  = H * (1.0 - s) + s * (1.0 - s) * q(s)
        yp(s) = '[s] y(s)

cone via lbfgs(800) >> newton disc q: cheb(64) quad 200
```

---

<p align="center">
  <a href="files/swarm/README.md"><img src="files/swarm/swarm.png" width="760" alt="The swarm crossing: a vortex of 24 collision-constrained trajectories"></a><br>
  <b><a href="files/swarm/README.md">swarm</a></b> — 24 agents crossing a ring under 15,732 pairwise separation constraints; the crossing becomes a vortex.<br>Check: the closest pair rides exactly on dmin, and scipy's SLSQP agrees to nine digits on a small instance.
</p>

```math
\min_{p}\ \tfrac1N\sum_{t,i}\Big(\|p_{t+1,i}-p_{t,i}\|^2+\lambda\,\|p_{t+1,i}-2p_{t,i}+p_{t-1,i}\|^2\Big)\ \ \text{s.t.}\ \ p_0=P_0,\ p_T=P_1,\ \|p_{t,i}-p_{t,j}\|^2\ge d_{\min,ij}^2\ \ (d_{\min,ii}=0)
```

```sel
traj = @[p: [T1, N, 2]] ((+[t] +[i] +[d] (p[t+1, i, d] - p[t, i, d])^2)
         + lam (+[t] +[i] +[d] (p[t+1, i, d] - 2 p[t, i, d] + p[t-1, i, d])^2)) / N
  st p[0, i, d] = P0[i, d],
     p[T, i, d] = P1[i, d],
     +[d] (p[t, i, d] - p[t, j, d])^2 >= dmin2[i, j]
```

## Finance and stochastics

<p align="center">
  <a href="files/merton/README.md"><img src="files/merton/merton.png" width="640" alt="Merton's problem three ways: wealth fan under the learned policy, allocation and consumption against the closed form, and the value function"></a><br>
  <b><a href="files/merton/README.md">merton</a></b> — one stochastic control problem solved in path space, by the HJB equation, and in closed form.<br>Check: the verification theorem says the three must agree, and they do.
</p>

```math
\begin{aligned}
\min_{h,p,q}\ &\int_0^1\int_{-0.7}^{0.7}\Big(R_{\mathrm{HJB}}^2 + R_{\mathrm{FOC}}^2 + R_{\mathrm{env}}^2\Big)\,dx\,dt + 10\int_{-0.7}^{0.7}\big(h(1,x) - e^{-\rho}\big)^2\,dx \\
R_{\mathrm{HJB}}&=-h_t+\big(r+p\,(\mu-r)-e^{q}\big)\,g+\tfrac12\sigma^2p^2d_2-e^{-\rho t-q} \\
R_{\mathrm{FOC}}&=(\mu-r)\,g+p\,\sigma^2d_2,\qquad R_{\mathrm{env}}=g-e^{-\rho t-2q} \\
g&=h-h_x,\qquad d_2=-2h+3h_x-h_{xx}
\end{aligned}
```

```sel
hjb = @[h: (R, R) -> R, pc: (R, R) -> R, qc: (R, R) -> R]
    (int[t: 0..1, x: -0.7..0.7]
        ( (-ht(t, x) + (r + pc(t, x) (mu - r) - exp(qc(t, x))) g(t, x)
           + 0.5 sig^2 pc(t, x)^2 d2(t, x) - exp(-rho t - qc(t, x)))^2
        + ((mu - r) g(t, x) + pc(t, x) sig^2 d2(t, x))^2
        + (g(t, x) - exp(-rho t - 2 qc(t, x)))^2 ))
    + 10 int[x: -0.7..0.7] (h(1, x) - exp(-rho))^2
hjb via adam(0.003, 20000) disc h: cheb(6, 6) disc pc: cheb(4, 4) disc qc: cheb(6, 6) quad 20
```

---

<p align="center">
  <a href="files/wiener/README.md"><img src="files/wiener/wiener.png" width="860" alt="GBM candles and paths, the learned hedge against Black-Scholes delta, the hedged P&L collapse, and the Kelly point"></a><br>
  <b><a href="files/wiener/README.md">wiener</a></b> — selections under a Wiener process: a variance-optimal hedge rediscovers Black–Scholes from sampled paths alone.<br>Check: the Kelly bet lands on Merton's closed form, and the learned delta matches Black–Scholes.
</p>

```math
\min_{h,\,c}\ \mathbb E_{z\sim\mathcal N(0,1)}\Big[\big((S_T-K)^+-\,c-\textstyle\sum_t h(t\,\Delta t,\,m(S_t))\,(S_{t+1}-S_t)\big)^2\Big],\qquad S_{t+1}=S_t\,(1+\sigma\sqrt{\Delta t}\,z_t),\ S_0=1,\quad m(s)=\tfrac{\ln s+1}{2}
```

```sel
hedge = @[h: (R, R) -> R, c: R] E[z ~ N(zs, 1)]
          (max(S[T] - K, 0) - c - +[t: 0..T-1] h(t * dt, m(S[t])) * (S[t+1] - S[t]))^2
  where S[t: 0..T] = S[t-1] * (1 + sig * sqrt(dt) * z[t-1]),
        S[0] = 1,
        m(s) = (log(s) + 1) / 2
hedge via lbfgs disc h: cheb(8, 8) samples 2048
```

---

<p align="center">
  <a href="files/frontier/README.md"><img src="files/frontier/frontier.png" width="860" alt="The efficient frontier, long-only frontier, capital market line and tangency portfolio, with the long-only transition map"></a><br>
  <b><a href="files/frontier/README.md">frontier</a></b> — Markowitz portfolio selection: the frontier traced by one sweep of constrained argmins.<br>Check: every portfolio matches its closed form (KKT, two-fund, tangency), and the long-only mandate matches scipy.
</p>

```math
\min_{w}\ w^{ \top}\Sigma\,w\quad\text{s.t.}\quad\textstyle\sum_i w_i=1,\ \ w^{ \top}\mu=r_t\qquad\qquad\max_{w}\ \frac{w^{ \top}\mu-r_f}{\sqrt{w^{ \top}\Sigma\,w}}\quad\text{s.t.}\quad\textstyle\sum_i w_i=1
```

```sel
port = @[w: [N]] w . (S w)
  st +[i] w[i] = 1, w . mu = rt
port via lbfgs

sharpe = @+[w: [N]] (w . mu - rf) / sqrt(w . (S w))
  st +[i] w[i] = 1
sharpe via lbfgs
```

## Learning

<p align="center">
  <a href="files/kan/README.md"><img src="files/kan/kan.png" width="860" alt="The three learned KAN edges overlapping sin(pi x), y squared, and an exponential"></a><br>
  <b><a href="files/kan/README.md">kan</a></b> — a 27-parameter Kolmogorov–Arnold network recovers every part of exp(sin(pi x) + y²) as a readable curve.<br>Check: a sel-free forward pass generalises to 2e-6, and each learned edge matches its formula part with R² > 0.99.
</p>

```math
\min_{A,B}\ \frac{1}{600}\sum_r\big(\mathrm{net}(A,B,X_r) - y_r\big)^2 + 10^{-9}\big(\lVert A\rVert^2+\lVert B\rVert^2\big),\qquad \mathrm{net} = \ell_B\circ\ell_A,\ \ \ell_C(x)_o = \textstyle\sum_{i,m} C_{oim}\,T_m(\tanh x_i)
```

```sel
cheb(m, s) = cos(m * acos1(s))
layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]
  where T[b: 0..len(x)-1, i: 0..len(C[0])-1, m: 0..len(C[0,0])-1] = cheb(m, tanh(x[b, i]))
net(A, B, x) = layer(B, layer(A, x))[:, 0]

kan = @[A: [1, 2, K], B: [1, 1, K]] mean((net(A, B, X) - y)^2) + 1e-9 * (sum(A^2) + sum(B^2))
kan via lbfgs(8000) start A: A0, B: B0
```

---

<p align="center">
  <a href="files/diffusion/README.md"><img src="files/diffusion/diffusion.png" width="860" alt="Reverse diffusion trajectories resolving noise into the four conditioned sprite classes"></a><br>
  <b><a href="files/diffusion/README.md">diffusion</a></b> — class-conditional DDPM from a 10-line residual MLP, trained twice: 8×8 pixels, and 32×32 images carried by 64 DCT coefficients.<br>Check: 32/32 samples drawn from pure noise classify as the class they were conditioned on, in both spaces.
</p>

```math
\min_{\theta}\ \mathbb E_{(x_t,\,t),\,\varepsilon}\ \tfrac{1}{D}\big\|\varepsilon_\theta(x_t,t)-\varepsilon\big\|^2
```

```sel
lin(n, m) ? W[m, n], b[m] = \x. W x + b
res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \x. x + W2 relu(W1 x + b1) + b2

net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout)

fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2) / Dout
fit via adam(0.003, 2000) batch 128
```

---

<p align="center">
  <a href="files/stories/README.md"><img src="files/stories/stories.png" width="860" alt="Held-out loss falling past the n-gram yardsticks, and the same story prompt continued at each checkpoint"></a><br>
  <b><a href="files/stories/README.md">stories</a></b> — a transformer learns English in minutes: 1.4M parameters on TinyStories, trained as one argmin.<br>Check: the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick.
</p>

```math
\min_{\theta}\ \mathbb E_{x}\ \tfrac1L\sum_t\mathrm{xent}\big(p_\theta(\cdot\mid x_{\le t}),\ x_{t+1}\big),\qquad\text{attention}=\mathrm{softmax}\Big(\tfrac{q\,k^{ \top}-M}{\sqrt{d_k}}\Big)v,\quad M=10^9\text{ on future positions, }0\text{ elsewhere}
```

```sel
block(dm) = attn(dm, 48, 4) >> ffn(dm, 4 dm)
net = embed(V, 192) >> posenc(L, 192) >> block(192) >> block(192) >> block(192) >> out(192, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 350) batch 64 measure 1024
```

---

<p align="center">
  <a href="files/modern/README.md"><img src="files/modern/modern.png" width="760" alt="Per-head held-out attention with one head locked on j = i-1, and the held-out loss between the bigram bound and the order-2 oracle"></a><br>
  <b><a href="files/modern/README.md">modern</a></b> — a modern Transformer block: tied embeddings, RoPE, grouped-query attention; one head locks onto exactly j = i−1 (the query itself carries the other half of the order-2 rule).<br>Check: a numpy forward pass agrees to 1e-15, and the rotary scores come out Toeplitz.
</p>

```math
\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
a_i&=e_i+\sum_{g,r}W_{o,gr}\sum_j\mathrm{softmax}_j\Big(\frac{\mathit{qa}_{gri}\cdot\mathit{ka}_{gj}+\mathit{qb}_{gri}\cdot\mathit{kb}_{gj}-M_{ij}}{\sqrt{d_k}}\Big)\,w_{gj},\qquad M_{ij}=10^9\,[\,j\gt i\,]
\end{aligned}
```

```sel
a[i] = e[i] + +[g, r] Wo[g, r] E[j ~ %[j; sqrt(dk)] (M[i, j] - (qa[g, r, i] . ka[g, j] + qb[g, r, i] . kb[g, j]))] w[g, j]

net = modern(V, 16, DK, 2, 2, 32)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32
```

---

<p align="center">
  <a href="files/video/README.md"><img src="files/video/video.png" width="860" alt="Estimated flow over the clip, prediction error maps, flow error against ground truth, and the rate accounting bars"></a><br>
  <b><a href="files/video/README.md">video</a></b> — next-frame prediction, the codec example's sequel: Horn and Schunck's 1981 optical-flow energy stated verbatim as a selection over two unknown fields, on a synthetic clip whose true motion is known exactly.<br>Check: SEL matches an independent CG solve to 2.5e-4 px, the flow recovers the true pan to 0.13 px, prediction is worth 19 dB — and the accounting shows dense motion costing more than it saves, while block motion brings the clip to 35% of all-intra.
</p>

```math
\min_{u,v}\ \overline{\big(I_x\,u+I_y\,v-I_t\big)^2}+\lambda\,\Big(\overline{|\nabla u|^2}+\overline{|\nabla v|^2}\Big)\qquad\text{(Horn--Schunck optical flow)}
```

```sel
flow = @[u: [n, n], v: [n, n]]
         mean((Ix * u + Iy * v - It)^2)
         + lam * (mean(dr(u)^2) + mean(dc(u)^2) + mean(dr(v)^2) + mean(dc(v)^2))
  where dr(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j] - W[i, j]
        dc(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)] - W[i, j]
```

---

<p align="center">
  <a href="files/circuit/README.md"><img src="files/circuit/circuit.png" width="860" alt="Ladder resistance converging to the golden-ratio conjugate, the bridge's diode operating points on Shockley's curve, the rectifier transient against Radau, and the tunnel diode's two co-content wells"></a><br>
  <b><a href="files/circuit/README.md">circuit</a></b> — four steps into SPICE territory, each one selection: Maxwell's minimum-heat theorem for a resistor ladder, a diode bridge solved as a convex co-content argmin, the rectifier's whole .TRAN as a single function unknown, and a tunnel diode marking where bistability ends the variational story.<br>Check: ladder == nodal solve == continued fraction (1e-10, heading for the golden-ratio conjugate); bridge |KCL| = 6e-11 with scipy's Newton pinned failing from a start the convex argmin shrugs off; rectifier vs stiff Radau 2.1e-3; both tunnel wells on the load line's roots.
</p>

```math
\min_{v}\ \tfrac12\sum_e g_e\,(B^{\mathrm r}v+s^{\mathrm r})_e^2+\sum_d\Big(I_sV_T\big(e^{u_d/V_T}-1\big)-I_s\,u_d\Big),\qquad u=B^{\mathrm d}v+s^{\mathrm d}\quad\text{(the co-content; its stationarity is KCL)}
```

```sel
bridge = @[v: [nf]] 0.5 * sum(gr * (Br v + sr)^2)
       + sum(isat * vt * (exp((Bd v + sd) / vt) - 1) - isat * (Bd v + sd))
```

---

<p align="center">
  <a href="files/tline/README.md"><img src="files/tline/tline.png" width="860" alt="Coax potential from the argmin, the lossy standing wave on its closed form, the single-stub walk to the Smith chart's center, and the broadband match above Fano's floor"></a><br>
  <b><a href="files/tline/README.md">tline</a></b> — the argmins hiding in the telegrapher's equations: the coax's Z0 as a ratio of two energy argmins (Dirichlet and its magnetostatic dual), the lossy line's steady state as one least-squares selection, single-stub matching walked on an actual Smith chart to its center, and broadband matching as a minimax selection pressed against Fano's integral limit.<br>Check: C and L on the log closed forms (2.2e-9 / 6.7e-11) with LC = mu eps; Z_in on the tanh transformation and the standing wave on the two-wave form (2.2e-16 / 4.2e-16); the stub argmin on the Smith chart's own solution at |Gamma| = 6e-32; the minimax equal to 60-start Nelder-Mead (3.4e-9), above Fano's floor, within the integral budget.
</p>

```math
\min_{f}\ \int_a^b\pi\,r\,f'(r)^2\,dr\quad\text{s.t.}\quad f(a)=1,\ f(b)=0\qquad\text{(the coax potential; }C\text{ and }L\text{ fall out of the minimum)}
```

```math
\mathrm{match}=\arg\min_{d,\,\mathit{ls}}\ \frac{(1-y_r)^2+y_t^2}{(1+y_r)^2+y_t^2},\qquad\mathit{gr2}+i\,\mathit{gi2}=(\mathit{gr}+i\,\mathit{gi})\,e^{-2id}
```

```sel
match = @[d: R, ls: R]
  ((1 - yr)^2 + yt^2) / ((1 + yr)^2 + yt^2)
  where gr2 = gr * cos(2 * d) + gi * sin(2 * d),
        gi2 = gi * cos(2 * d) - gr * sin(2 * d), ...
```

---

<p align="center">
  <a href="files/overdrive/README.md"><img src="files/overdrive/overdrive.png" width="840" alt="Op-amp diode soft-clipper at three drive levels: output waveforms, virtual-ground error and diode conduction, hysteresis loops, and the odd-only harmonic spectrum"></a><br>
  <b><a href="files/overdrive/README.md">overdrive</a></b> — a Tube Screamer-style op-amp diode clipper, the whole cycle as one KCL least-squares selection with a periodicity constraint, rendered to a playable note (<a href="files/overdrive/overdrive.wav">overdrive.wav</a>).<br>Check: the waveform matches scipy's integration of the same ODE to its periodic steady state (~2e-5), the clean gain lands on the RC closed form to 1%, THD climbs 9.4% → 17.9% with drive, and every even harmonic sits at the −100 dB floor.
</p>

```math
\min_{u}\ \int_0^1\Big(\tfrac{v_{\mathrm{in}}-v_-}{R_{\mathrm{in}}}+\tfrac{v_{\mathrm{out}}-v_-}{R_f}+i_D(v_{\mathrm{out}}-v_-)+C_f\tfrac{d}{dt}(v_{\mathrm{out}}-v_-)\Big)^2dt\ \ \text{s.t.}\ u(0)=u(1),\qquad v_-=\tfrac{u}{A},\ v_{\mathrm{out}}=-V_{\mathrm{rail}}\tanh\tfrac{u}{V_{\mathrm{rail}}}
```

```sel
overdrive = @[u: R -> R]
  int[t: 0.0..1.0] (
    (vin(t) - u(t) / A) / Rin
    + (vout(t) - u(t) / A) / Rf
    + i_diode(vout(t) - u(t) / A)
    + Cf * dvdf(t)
  )^2
  st u(0) = u(1)
  where vout(t) = -Vrail * tanh(u(t) / Vrail)
        vd(t)   = vout(t) - u(t) / A
        dvdf(t) = '[t] vd(t)

overdrive via lbfgs(600) >> newton disc u: cheb(128) quad 320
```

---

<p align="center">
  <a href="files/schmitt/README.md"><img src="files/schmitt/schmitt.png" width="840" alt="Plain NOT gate vs Schmitt trigger on one slow noisy ramp: the plain gate chatters through the threshold while positive feedback snaps once, and the transfer curves show the bounce loops against a single hysteresis loop"></a><br>
  <b><a href="files/schmitt/README.md">schmitt</a></b> — a plain inverting gate and a Schmitt trigger on the same slow noisy ramp, both gate ODEs solved whole; the bistable trigger needs a staged solve, seeded with the memoryless gate's solution, to escape a wrong-switch-time local minimum.<br>Check: both waveforms match scipy's integration within 0.05 V, the plain gate's transitions carry >1.5 V of excess travel vs <0.05 V for the trigger, and the trigger switches exactly at its own VT+ = 2.01 V and VT− = 1.29 V.
</p>

```math
\min_{h}\ \int_0^1\big(\tau\,\dot v+v-V_{dd}\,\sigma(G\,(v_+-v_{\mathrm{in}}))\big)^2\,dt,\qquad v(t)=V_{dd}+t\,h(t),\quad v_+=(1-\beta)V_{\mathrm{ref}}+\beta v,\quad\sigma(x)=\tfrac12(1+\tanh x)
```

```sel
gate_res(h, beta) =
  int[t: 0.0..1.0] (tau * vp(t) + v(t) - target(t))^2
  where v(t)      = Vdd + t * h(t)
        vp(t)     = '[t] v(t)
        vplus(t)  = (1.0 - beta) * Vref + beta * v(t)
        target(t) = Vdd * 0.5 * (1.0 + tanh(G * (vplus(t) - vin(t))))

plain   = @[h: R -> R] gate_res(h, 0.0)
schmitt = @[h: R -> R] gate_res(h, beta_s)
```

---

<p align="center">
  <a href="files/pll/README.md"><img src="files/pll/pll.png" width="860" alt="The found phase detectors at three noise levels against the textbook sin and the theory curve -p'/p: as the noise grows, the selected harmonics bend away from sin and onto the theory curve, with the held-out win growing to 6.6%"></a><br>
  <b><a href="files/pll/README.md">pll</a></b> — a phase-locked loop twice over: the loop gains tuned by differentiating through the whole loop, lock-in included; then the textbook sin detector replaced by four free harmonics across 128 drifting loops, and the calculus bends them onto -p'/p, the optimal detector for the wrapped noise density -- a formula the program is never given.<br>Check: an independent numpy re-simulation re-measures every reported objective to 1e-9, the tuned gains fall as the noise rises, the found detector never loses to sin held out on 30 fresh batches (+1.8% at noise 0.6, +6.6% at 1.0), and it correlates with the theory curve at r > 0.98 where the data constrains it.
</p>

```math
\mathrm{best}=\arg\min_{c,\,q}\ \frac{1}{(T{+}1)M}\sum_{t,m}\big(1-\cos(\theta_{t,m}-\phi_{t,m})\big),\quad\phi_{t+1}=\phi_t+\omega_t+d_c(y_t-\phi_t),\ \omega_{t+1}=\omega_t+q\,d_c(y_t-\phi_t),\ \phi_0=\omega_0=0,\quad d_c(x)=\textstyle\sum_{k=1}^{4}c_k\sin kx
```

```sel
det(c, x) = c[0] sin(x) + c[1] sin(2 x) + c[2] sin(3 x) + c[3] sin(4 x)

cost(c, q) = (+[t, m] (1 - cos(theta[t, m] - ph[t, m]))) / ((T + 1) * M)
  where ph[t: 0..T] = ph[t-1] + om[t-1] + det(c, y[t-1] - ph[t-1])
        om[t: 0..T] = om[t-1] + q * det(c, y[t-1] - ph[t-1])

best = @[b: [5]] cost([b[0], b[1], b[2], b[3]], b[4])
best via adam(0.003, 200) >> lbfgs start b: [a[0], 0.0, 0.0, 0.0, a[1]]
```

---

<p align="center">
  <a href="files/lqr/README.md"><img src="files/lqr/lqr.png" width="860" alt="The LQR trajectory settling to the origin, and the argmin's control sequence lying exactly on the Riccati dynamic-programming solution"></a><br>
  <b><a href="files/lqr/README.md">lqr</a></b> — finite-horizon optimal control as one argmin: a double integrator driven to the origin, the trajectory defined by the recurrence so every candidate control sequence is dynamically feasible (single shooting), against the backward Riccati recursion run independently.<br>Check: controls, trajectory and objective match dynamic programming to 8.7e-14 / 1.1e-14 / 2.8e-14; the strictly convex quadratic solves in newton's first step, Hessian certified positive definite.
</p>

```math
\min_{u}\ \sum_{t=0}^{H-1}\big(x_{t+1}^{ \top}Q\,x_{t+1}+u_t^{ \top}R\,u_t\big)+x_H^{ \top}Q_f\,x_H\quad\text{s.t.}\quad x_{t+1}=A\,x_t+B\,u_t,\ x_0\ \text{given}
```

```sel
lqr = @[u: [H, 1]]
  (+[t] (x[t+1] . (Q x[t+1]) + u[t] . (R u[t]))) + x[H] . (Qf x[H])
  where x[t: 0..H] = A x[t-1] + B u[t-1], x[0] = x0
```

---

<p align="center">
  <a href="files/bec/README.md"><img src="files/bec/bec.png" width="860" alt="Condensate density with eight vortex cores, superfluid current streamlines circulating around each, and the phase field's 2-pi pinwheels"></a><br>
  <b><a href="files/bec/README.md">bec</a></b> — a rotating Bose-Einstein condensate: the Gross-Pitaevskii energy over a complex order parameter, with a continuum norm constraint: the seed places eight quantised vortices — one central, seven in a ring — and the minimiser relaxes them; no lower state was found from ten independent layouts.<br>Check: the norm and energy re-measured by trapezoid rule, the walls carry no density (the check that catches a truncating box), and the phase circulation around every core is +1.0000 exactly.
</p>

```math
\min_{\psi=u+iv}\ \int_{[-6,6]^2}\Big(\tfrac12|\nabla\psi|^2+\tfrac12 r^2|\psi|^2+\tfrac{g}{2}|\psi|^4-\Omega\,\mathrm{Re}\,\psi^{*}L_z\psi\Big)\,dA\quad\text{s.t.}\quad\int|\psi|^2=1,\qquad L_z=-i(x\,\partial_y-y\,\partial_x)
```

```sel
bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -6..6, y: -6..6] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -6..6, y: -6..6] (u(x, y)^2 + v(x, y)^2) = 1

bec via lbfgs disc u: cheb(34, 34), v: cheb(34, 34) quad 50
```

---

<p align="center">
  <a href="files/codec/README.md"><img src="files/codec/codec.png" width="860" alt="Grace Hopper's portrait, the VAE codec's reconstruction, and PCA at the same bit budget, with detail crops"></a><br>
  <b><a href="files/codec/README.md">codec</a></b> — a VAE trained on one image's own 32x32 patches, shipped decoder and all: the four-line ELBO uses the runtime's reparameterised draws and closed-form KL.<br>Check: the shipped numpy decoder matches SEL's forward pass to 2e-15, and the VAE beats PCA at the same bit budget by 1.0 dB — while the README's accounting keeps the losses: JPEG wins at every size tried, PCA wins on smooth photographic content, and bit allocation wins nothing because the KL already whitened the latents.
</p>

```math
\min_{\theta,\phi}\ \mathbb E_{x,\,\varepsilon}\Big[\tfrac{1}{2\sigma^2}\big\|g_\theta(z)-x\big\|^2+\sum_i\mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i)\,\big\|\,\mathcal N(0,1)\big)\Big],\qquad z=\mu_\phi(x)+\sigma_\phi(x)\,\varepsilon
```

```sel
elbo = @ E[(x, e) ~ Dtr] (sum((g(z) - x)^2) / (2 s2) + +[i: 0..K-1] KL(N(mu[i], sd[i]), N(0, 1)))
  where u = f(x)
        mu = u[0..K-1]
        sd = exp(u[K..2 K - 1] / 2)
        z = mu + sd * e
```

---

<p align="center">
  <a href="files/transformer/README.md"><img src="files/transformer/transformer.png" width="520" alt="The trained attention map"></a><br>
  <b><a href="files/transformer/README.md">transformer</a></b> — a causal LM in 30 lines; attention finds the one position that matters.<br>Check: beats the bigram bound without beating the oracle (the mask does not leak).
</p>

```math
\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
\mathrm{net}&=\mathrm{out}(16,V)\circ\mathrm{ffn}(16,32)\circ\mathrm{attn}(16,8)\circ\mathrm{posenc}(L,16)\circ\mathrm{embed}(V,16)
\end{aligned}
```

```sel
net = embed(V, 16) >> posenc(L, 16) >> attn(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32
```

---

<p align="center">
  <a href="files/router/README.md"><img src="files/router/router.png" width="860" alt="Left: the routing distribution over blocks per query position, exactly one-hot, on the block holding the far source at most positions. Right: held-out loss bars for routing, dense and pooled attention against the chance and oracle lines."></a><br>
  <b><a href="files/router/README.md">router</a></b> — attention that routes: a pooled block summary picks WHERE to look, exact attention does the reading; top-1 at inference, so a query reads W + K + B positions, not L.<br>Check: beats mean-pooled blocks on 3/3 seeds; the per-position loss sits at the oracle exactly where the router picks the right block and near chance where it misses; forcing top-1 routing changes the loss by 0.00000; a numpy replica matches the solved model to 1e-15.
</p>

```math
\begin{aligned}
y_i &= x_i + \mathrm{attn}_{j \in (i-W,\,i]}(x_i, x_j) + [\,i\ge B\,]\sum_{b\ \text{finished}} \pi_b(i)\,\mathrm{attn}_{j \in \mathrm{block}\,b}(x_i, x_j) \\
\pi(i)&=\mathrm{softmax}_{b\ \text{finished}}\ q_r(x_i)\cdot k_r(\bar x_b)/\tau_c\qquad\text{(}b\text{ is finished when its last position is before }i\text{)}
\end{aligned}
```

```sel
pick(i, b) = E[j ~ %[j; sqrt(dk)] ((M[i, j] + Mw[b, j]) - (qf[i] . kf[j]))] vf[j],
yc[i] = has_c[i] * (E[b ~ %[b; tc] (Mc[i, b] - (qr[i] . kr[b]))] pick(i, b)),
y[i] = xs[i] + yf[i] + yc[i]
```

---

<p align="center">
  <a href="files/slowrl/README.md"><img src="files/slowrl/slowrl.png" width="860" alt="Left: held-out loss per round falling from chance to 0.834 with the reward spread starting flat and exploding by round 2 as the loss dives. Right: the final routing policy tracking the blocks that hold the far source."></a><br>
  <b><a href="files/slowrl/README.md">slowrl</a></b> — a slow pathway: the routing table is data, no gradient flows through it; GRPO moves it on the model's own prediction loss while adam trains the predictor underneath.<br>Check: the group's rewards are flat until the fast pathway makes routing consequential (spread ×1352 by round 2); the loss falls from chance 1.388 to 0.834 — and falls under a frozen-uniform control too, so the policy update's pinned effect is its mass concentrating on the far source's block, which the control cannot do; frozen-predictor reward evals match a numpy replica to 1e-15.
</p>

```math
\theta_{k+1}=\theta_k+\eta\,\frac1G\sum_{g,i}\min\big(\rho\,A_g,\ \mathrm{clip}(\rho,1\pm\epsilon)A_g\big)\nabla_\theta\log\pi_\theta(b_{g,i}\,|\,i),\qquad R_g=-\mathrm{loss}(\text{predictor}\,|\,\text{routing}_g)
```

```math
y_i=\mathit{xs}_i+\mathit{yf}_i+\mathit{yc}_i,\qquad\mathit{yc}_i=\mathrm{has\_c}_i\sum_b\mathit{PI}_{ib}\,\mathrm{pick}(i,b)
```

```sel
yc[i] = has_c[i] * (+[b] PI[i, b] pick(i, b)),
y[i] = xs[i] + yf[i] + yc[i]
```

---

<p align="center">
  <a href="files/grpo/README.md"><img src="files/grpo/grpo.png" width="760" alt="GRPO learning curves and final policy"></a><br>
  <b><a href="files/grpo/README.md">grpo</a></b> — GRPO in 25 lines; the flat rows where the policy never finds the answer are the sparse-reward story.<br>Check: the surrogate's gradient matches the policy-gradient formula to 1e-12.
</p>

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\tfrac1G\sum_g\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1 \pm \epsilon)\,A_g\big)-\beta\,\mathrm{KL}\big(\pi_W(\cdot|c)\,\|\,\pi_{W_0}(\cdot|c)\big)\Big],\quad\rho_g=\tfrac{\pi_W(s_g|c)}{\pi_{\theta_{k-1}}(s_g|c)},\ A_g=\tfrac{R_g-\bar R}{\mathrm{std}(R)+10^{-6}}
```

```sel
th[k]     = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0]     = W0
th via adam(0.05, 4) iterations 40

score(W)  = E[c ~ prompts] E[a ~ pi(W, c)] r[c, a]
curve[k]  = score(th[k])
```

---

<p align="center">
  <a href="files/zoo/README.md"><img src="files/zoo/zoo.png" width="760" alt="The post-training zoo frontier"></a><br>
  <b><a href="files/zoo/README.md">zoo</a></b> — nine post-training methods: eight share one reward-vs-KL frontier, reference-free SimPO sits below it.<br>Check: every preference loss matches an independent scipy optimisation.
</p>

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\mathrm{sur}(W,\theta_{k-1},c)-\beta\,\mathrm{KL}\big(\pi_W(\cdot|c)\,\|\,\pi_{W_0}(\cdot|c)\big)\Big],\qquad\mathrm{sur}\in\{\mathrm{surRF},\ \mathrm{surLO},\ \mathrm{surGR},\ \mathrm{surDR}\}
```

```sel
thRF[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surRF(W, thRF[k-1], c) - bkl kl(W, c)
thRF[0] = zoo_W0
thRF via adam(0.1, 4) iterations 15
curveRF[k] = score(thRF[k])
```

---

<p align="center">
  <a href="files/hello/README.md"><img src="files/hello/hello.png" width="520" alt="The bigram transition matrix"></a><br>
  <b><a href="files/hello/README.md">hello</a></b> — the first program: a bigram of Shakespeare, and what it learned.
</p>

```math
\min_{W}\ \mathbb{E}_{(c,\,c')\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(W_{c},\,c'\big)
```

```sel
embed(v, d) ? Em[v, d] = \x. Em[x]
lin(n, m) ? W[m, n], b[m] = \x. W x + b
net   = embed(V, 16) >> flat >> lin(128, 256) >> tanh >> lin(256, V)

fit   = @ E[(x, y) ~ Dtr] xent(net x, y[7])
fit   via adam(0.003, 4000) batch 256
```

## Solvers and machinery

<p align="center">
  <a href="files/wells/README.md"><img src="files/wells/wells.png" width="860" alt="A surface with three valleys and lines from twelve starts to the valley each one reached"></a><br>
  <b><a href="files/wells/README.md">wells</a></b> — twelve starts, twelve certified answers, three valleys: what a certificate does and does not say.<br>Check: a 601 by 601 grid search polished by scipy finds the same three minima.
</p>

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

---

<p align="center">
  <a href="files/chirp/README.md"><img src="files/chirp/chirp.png" width="860" alt="A one-mode fit leaving a clear wave behind, and a two-mode fit leaving only a small ripple"></a><br>
  <b><a href="files/chirp/README.md">chirp</a></b> — the residuals of a one-mode fit name the mode it is missing; the second fit leaves only the ripple.<br>Check: scipy's least squares to 1e-6, and a Fourier scan of what each fit leaves.
</p>

```math
\min_{a,b,d,\omega}\ \sum_i \Big(y_i - e^{-d\,t_i}\big(a\cos\omega t_i + b\sin\omega t_i\big)\Big)^2
```

```sel
one = @[a: R, b: R, d: R, w: R] +[i] (y[i] - mode(a, b, d, w)[i])^2
one via lbfgs >> newton start a: 1.0, b: 0.0, d: 0.15, w: 2.5
```

---

<p align="center">
  <a href="files/optimizers/README.md"><img src="files/optimizers/optimizers.png" width="520" alt="Step rules on the Rosenbrock valley"></a><br>
  <b><a href="files/optimizers/README.md">optimizers</a></b> — optimizers written in SEL (<code>via rule(step)</code>), raced down the Rosenbrock valley.<br>Check: the SEL sgd rule reproduces <code>via sgd</code> exactly.
</p>

```math
\min_{p}\ f(p)=(1-p_0)^2+100\,(p_1-p_0^2)^2,\qquad x_{k+1}=x_k-\eta\,(\beta\,m_k+\nabla f(x_k)),\ \ m_{k+1}=\beta\,m_k+\nabla f(x_k)
```

```sel
gd(x, gr)     = x - 0.0015 gr
mom(x, gr, m) = (x - 0.0015 (0.95 m + gr), 0.95 m + gr)
sgn(x, gr, m) = (x - 0.01 sign(0.9 m + gr), 0.9 m + gr)

fit = @[p: [2]] lo(p)
fit via rule(mom) steps 500 start p: p0
```

---

<p align="center">
  <a href="files/bilevel/README.md"><img src="files/bilevel/bilevel.png" width="640" alt="Hyperparameter tuned through an inner solve"></a><br>
  <b><a href="files/bilevel/README.md">bilevel</a></b> — differentiating <i>through</i> a solver: the ridge penalty tuned by gradient, not a grid.<br>Check: closed forms throughout, and scipy's scalar search lands on the same λ.
</p>

```math
\min_{\lambda\ge 0}\ \big\|y_{\mathrm{va}}-X_{\mathrm{va}}\,w^*(\lambda)\big\|^2,\qquad w^*(\lambda)=\arg\min_{w}\ \|y_{\mathrm{tr}}-X_{\mathrm{tr}}\,w\|^2+\lambda\|w\|^2
```

```sel
R(l) = @[w: [d]] ||ytr - Xtr w||^2 + l ||w||^2
R via newton

tune = @[l >= 0] ||yva - Xva R(l)||^2
tune via lbfgs
```

## Not pictured

* [`programs.sel`](files/programs.sel), [`learning.sel`](files/learning.sel) — the core
  battery: least squares, ridge + tuning, SVM, k-means, an oscillator BVP,
  MLP classification, attention, games, MPC, and more; run them with
  [`run_examples.py`](files/run_examples.py), checked in `tests/test_runtime.py`.
* [`rosetta.sel`](files/rosetta.sel) — one of each surface form, for the printer
  round-trip.
* [`compiled/`](files/compiled/) — the standalone JAX that `sel compile` emits for
  the battery, kept readable on purpose.
