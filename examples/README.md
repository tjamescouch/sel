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

Every example below is a small sel program, a `run.py` that solves it and
checks it against an independent reference (numpy, scipy, closed forms,
RK45, finite differences, a DST spectral solve), and at most one picture,
drawn from the solved program. A folder holds `<name>.sel` (the program),
`run.py` (`setup` / `solve` / `check` / `draw`), `reference.py` with the
single copy of that independent check, `README.md`, and the picture. Click
through for the program and the story.

```
python examples/files/make_images.py        # regenerate every picture and verify each one landed (~5 min)
```

## Physics and PDEs

<p align="center">
  <a href="vortex/"><img src="vortex/vortex.png" width="860" alt="Three 3D Navier-Stokes Burgers-Rott vortex regimes: inward-spiraling, axially-stretching streamlines, teal to orange with core speed"></a><br>
  <b><a href="vortex/">vortex</a></b> — the Burgers–Rott vortex family of the 3D Navier–Stokes equations, at three viscosities.<br>Check: each circulation profile matches the exact closed form.
</p>

```sel
res(v, nu) = int[r: 0.02..1.0] (0.5 * gam * r * gp(r) + nu * (gpp(r) - gp(r) / r))^2
  where g(r)   = r^2 + r * (1.0 - r) * v(r)
        gp(r)  = '[r] g(r)
        gpp(r) = '[r] gp(r)

stretched = @[v: R -> R] res(v, nu_high)
stretched via newton disc v: cheb(16) quad 32
```

<p align="center">
  <a href="turing/"><img src="turing/turing.png" width="760" alt="Gray-Scott Turing patterns forming over time in three regimes"></a><br>
  <b><a href="turing/">turing</a></b> — Gray–Scott reaction–diffusion: two coupled recurrences, 3,500 steps as one scan.<br>Check: the scan matches a numpy loop to 4e-15, and the feed/kill rates are recovered to ten digits by differentiating through the rollout.
</p>

```sel
U[t: 0..T] = U[t-1] + dt (Du (A U[t-1] + U[t-1] A) - U[t-1] * V[t-1]^2 + f (1 - U[t-1]))
V[t: 0..T] = V[t-1] + dt (Dv (A V[t-1] + V[t-1] A) + U[t-1] * V[t-1]^2 - (f + k) V[t-1])
```

<p align="center">
  <a href="orbitals/"><img src="orbitals/orbitals.png" width="860" alt="The 1s, 2p and 3d electron clouds of an artificial atom"></a><br>
  <b><a href="orbitals/">orbitals</a></b> — the s, p and d shells of an artificial atom, each a selection over a function of three variables.<br>Check: the energies match the closed forms to ~2e-5; the clouds are draws from each solved orbital's own |ψ|².
</p>

```sel
s1 = @[us: (R, R, R) -> R]
  int[x: -4..4, y: -4..4, z: -4..4]
    (0.5 (('[x] us(x, y, z))^2 + ('[y] us(x, y, z))^2 + ('[z] us(x, y, z))^2)
     + V(x, y, z) us(x, y, z)^2)
  st int[x: -4..4, y: -4..4, z: -4..4] us(x, y, z)^2 = 1
s1 via newton disc us: cheb(16, 16, 16) quad 20
```

<p align="center">
  <a href="maxwell/"><img src="maxwell/maxwell.png" width="820" alt="The light cone of a radiating dipole, and its E and B fields"></a><br>
  <b><a href="maxwell/">maxwell</a></b> — Maxwell's equations in tensor form: the field of a radiating dipole as one spacetime least-squares selection.<br>Check: the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away.
</p>

```sel
em = @[p: (R, R, R) -> R, q: (R, R, R) -> R, r: (R, R, R) -> R]
  int[t: 0..Tend, x: 0..1, y: 0..1]
    ((gauss(t, x, y) - rho(t, x, y))^2 + (ampx(t, x, y) - jx(t, x, y))^2
     + (ampy(t, x, y))^2 + (faraday(t, x, y))^2)
em via newton disc p: cheb(12, 16, 16) disc q: cheb(12, 16, 16) disc r: cheb(12, 16, 16) quad 22
```

<p align="center">
  <a href="choreo/"><img src="choreo/choreo.png" width="520" alt="The figure-eight"></a><br>
  <b><a href="choreo/">choreo</a></b> — three bodies, one curve: the figure-eight as a strict local minimum of the action, seed-selected.<br>Fourier coefficients as unknowns; Newton, integrated without sel, keeps the bodies on the curve to 2e-6.
</p>

```sel
action(A, B) = (n / 2) * mean(dX^2 + dY^2)
             + (n / 2) * (+[d: 1..n-1] mean(gap(d)^(-1/2)))

orbit = @[A: [K], B: [K]] action(A, B)
orbit via lbfgs
```

<p align="center">
  <a href="soapfilm/"><img src="soapfilm/soapfilm.png" width="520" alt="The soap film"></a><br>
  <b><a href="soapfilm/">soapfilm</a></b> — the minimal surface pinned to a wavy wire.<br>The whole problem is three lines:
</p>

```sel
area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
area via lbfgs disc v: cheb(14, 12)
```

<p align="center">
  <a href="schrodinger/"><img src="schrodinger/schrodinger.png" width="860" alt="Schrödinger eigenstates in a harmonic and a double well"></a><br>
  <b><a href="schrodinger/">schrodinger</a></b> — eigenstates as selections: argmin ⟨ψ|H|ψ⟩ st ‖ψ‖ = 1, excited states by one more constraint.<br>Check: harmonic well exact to 4e-12; the double-well tunnelling pair matches an independent eigensolver.
</p>

```sel
h2 = @[u2: R -> R]
  int[x: -6..6] (0.5 dpsi(u2)(x)^2 + Vh(x) u2(x)^2)
  st int[x: -6..6] u2(x)^2 = 1,
     int[x: -6..6] u2(x) u0(x) = 0,
     int[x: -6..6] u2(x) u1(x) = 0
h2 via newton disc u2: cheb(48)
```

<p align="center">
  <a href="bell/"><img src="bell/bell.png" width="820" alt="Uniform vs centre-loaded string: mass densities, solved eigenmodes, and the pluck spectra stretching from the harmonic 1:2:3 to the bell-like 1:2.30:3.58"></a><br>
  <b><a href="bell/">bell</a></b> — the bead-loaded string: three eigenmodes by deflation, the witness objective is ½ω², and the solved spectrum is synthesised into sound (<a href="bell/bell.wav">bell.wav</a>).<br>Check: frequencies match a finite-difference Sturm–Liouville solve to 1e-4, the uniform string lands on 1:2:3 to 1e-6, the loaded one on the inharmonic 1:2.3049:3.5818, and the note's FFT peaks sit at f₀ times those ratios.
</p>

```sel
m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40
```

<p align="center">
  <a href="blowup/"><img src="blowup/blowup.png" width="860" alt="Three discrete self-similar blow-up modes and eigenvalues, the finite-time collapse, and the space-time singularity cone"></a><br>
  <b><a href="blowup/">blowup</a></b> — finite-time blow-up of u<sub>t</sub> = u<sub>xx</sub> + u³: profile and quantized eigenvalue solved jointly.<br>Check: every mode matches RK45 shooting (the bell to 7e-13).
</p>

```sel
mode0 = @[v: R -> R, lam: R] res(v, lam)
  st (1.0 - (2.5 / L)^2) * (A + 2.5^2 * v(2.5)) <= -0.5
mode1 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 0.2, lam <= 1.6
mode2 = @[v: R -> R, lam: R] res(v, lam)
  st lam >= 1.8
mode0 via newton disc v: cheb(20) quad 40 start lam: -0.4
```

<p align="center">
  <a href="nls3d/"><img src="nls3d/nls3d.png" width="860" alt="Three branches of the 3D NLS self-similar collapse profile with their nonlinear eigenvalues, and the physical-space wave collapse"></a><br>
  <b><a href="nls3d/">nls3d</a></b> — 3D supercritical NLS collapse: the complex profile and both nonlinear eigenvalues in one selection, three branches from three starts.<br>Check: each branch is confirmed by independent RK45 shooting (to 2.8e-8).
</p>

```sel
nls3d = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d via newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0

nls3d_far = @[f: R -> R, g: R -> R, A: R, b: R] obj(f, g, A, b)
nls3d_far via lbfgs >> newton disc f: cheb(22) disc g: cheb(22) quad 48 start A: A0 start b: b0
```

<p align="center">
  <a href="stokes/"><img src="stokes/stokes.png" width="520" alt="Stokes flow"></a><br>
  <b><a href="stokes/">stokes</a></b> — least dissipation <code>st div(u) = 0</code>: a constraint on a continuum.<br>Check: exact to 2e-9.
</p>

```sel
stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u1(x, y))^2 + ('[y] u1(x, y))^2 + ('[x] u2(x, y))^2 + ('[y] u2(x, y))^2)
     - f1(x, y) u1(x, y) - f2(x, y) u2(x, y))
  st div(u)(x, y) = 0
stokes via newton disc v: cheb(14, 12)
```

<p align="center">
  <a href="trefoil/"><img src="trefoil/trefoil.png" width="520" alt="The charged trefoil"></a><br>
  <b><a href="trefoil/">trefoil</a></b> — the potential of a charged knot: 3-D Poisson as an energy argmin.<br>Check: a DST spectral solve.
</p>

```sel
field = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - rho(x, y, z) u(x, y, z))
  where u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
field via newton disc w: cheb(12, 12, 12) quad 32
```

<p align="center">
  <a href="pendulum/"><img src="pendulum/pendulum.png" width="520" alt="Pendulum phase portrait"></a><br>
  <b><a href="pendulum/">pendulum</a></b> — an ODE as an argmin.<br>Check: RK45 dots on every curve.
</p>

```sel
swing = @[th: R -> R] int[t: 0..20] (th''(t) + c th'(t) + sin(th(t)))^2
          st  th(0) = th0,  th'(0) = 0
swing via lsq disc th: cheb(48)
```

## Imaging

<p align="center">
  <a href="ct/"><img src="ct/ct.png" width="640" alt="Phantom, sinogram, and four CT reconstructions: backprojection, FBP, ridge, and nonnegative TV"></a><br>
  <b><a href="ct/">ct</a></b> — computed tomography: Beer–Lambert, the Radon transform, filtered backprojection, and the argmin that replaces it.<br>Check: every route matches an independent NumPy/SciPy reference, and nonnegative TV halves the RMSE.
</p>

```sel
ridge = @[x: [m, m]]      fid(x) + 0.5 l2 sum(x^2)
tvct  = @[x: [m, m] >= 0] fid(x) + ltv tv(x)
```

<p align="center">
  <a href="dicom/"><img src="dicom/dicom.png" width="640" alt="A real DICOM CT slice and three reconstructions of it, shown in a wide and a soft-tissue window"></a><br>
  <b><a href="dicom/">dicom</a></b> — the ct program, byte for byte, on a real DICOM slice, virtually re-scanned with Poisson noise (research demo, not clinical).<br>Check: FBP and ridge match the references to 1e-10, TV matches scipy and reads 36 HU against FBP's 61.
</p>

```sel
-- the ct example's program, pointed at a real scanner slice
tvct    = @[x: [m, m] >= 0] fid(x) + ltv tv(x)
tvct  via lbfgs
```

<p align="center">
  <a href="denoise/"><img src="denoise/denoise.png" width="860" alt="Five variational denoisers on one phantom: Tikhonov blurs, Laplacian rings, TV staircases, Huber-TV smooths, L1-TV shrugs off impulses"></a><br>
  <b><a href="denoise/">denoise</a></b> — the denoising family, one line apart; L1 fidelity shrugs off the impulses that pockmark every L2 method.<br>Check: the quadratic two match exact DCT closed forms, the nonlinear three match scipy.
</p>

```sel
tikhonov = @[u: [N, N]] fid2(u) + lam_h1 * sum(g2(u))
tv       = @[u: [N, N]] fid2(u) + lam_tv * sum(sqrt(g2(u) + eps))
l1_tv    = @[u: [N, N]] fid1(u) + lam_l1 * sum(sqrt(g2(u) + eps))
```

<p align="center">
  <a href="color/"><img src="color/color.png" width="860" alt="The three color-matching lobes, and three reconstructed reflectance spectra sitting on their closed-form smoothest metamers"></a><br>
  <b><a href="color/">color</a></b> — spectral upsampling for rendering: the smoothest reflectance in [0, 1] whose three tristimulus integrals land on a target color.<br>Check: each spectrum matches the closed-form QP (R'' spanned by the lobes) to ~4e-6, energy to six decimals.
</p>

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
  <a href="schwarz/"><img src="schwarz/schwarz.png" width="860" alt="Schwarz P and Neovius triply periodic minimal surfaces found by minimising extracted area"></a><br>
  <b><a href="schwarz/">schwarz</a></b> — differentiable marching tetrahedra, no lookup table: minimise the area of the extracted surface and triply periodic minimal surfaces come out; two starts find Schwarz P and Neovius.<br>Check: an explicit welded triangulation agrees on the area, P lands on the published 2.345103, and the Euler characteristics give the published genera 3 and 9.
</p>

```sel
FP(a) = sym(1,0,0) + a[0] * sym(1,1,1) + a[1] * sym(2,1,0) + a[2] * sym(3,0,0) + a[3] * sym(2,2,1) + a[4] * sym(3,1,1)
schwarz = @[a: [5]] area(FP(a))
schwarz via lbfgs(200) start a: a0
```

<p align="center">
  <a href="dualcontour/"><img src="dualcontour/dualcontour.png" width="520" alt="Dual contouring of a cube minus a ball, one vertex per cell"></a><br>
  <b><a href="dualcontour/">dualcontour</a></b> — an isosurface as one argmin: every cell's vertex is the least-squares point of its crossing-edge tangent planes (dual contouring).<br>Check: every vertex sits on the field's zero set, and the edge-degeneracy sliders are counted, not hidden.
</p>

```sel
surface = @[v: [n, n, n, 3]] sum(hit * (r - q)^2) + 0.001 * sum(v^2)
  where r[i: 0..n-1, j: 0..n-1, k: 0..n-1, e: 0..11] = +[d: 0..2] W[i,j,k,e,d] * v[i,j,k,d]
surface via lbfgs(300)
```

<p align="center">
  <a href="transport/"><img src="transport/transport.png" width="860" alt="Displacement interpolation carrying @ into lambda"></a><br>
  <b><a href="transport/">transport</a></b> — entropic optimal transport by its concave dual: 4,000 duals against a 3.96-million-entry kernel in ~2 s.<br>Check: matches a log-domain Sinkhorn fixed point entrywise.
</p>

```sel
plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
```

<p align="center">
  <a href="elastica/"><img src="elastica/elastica.png" width="860" alt="The elastica pitchfork, buckled rod shapes, and the energy split at pi squared"></a><br>
  <b><a href="elastica/">elastica</a></b> — Euler buckling as a constrained selection: above &lambda;<sub>c</sub> = &pi;&sup2; the straight rod is a constrained saddle, and a cold start walks down to the buckled branch.<br>Check: the exact elliptic pitchfork &radic;&lambda; = 2K(sin &theta;<sub>m</sub>/2), and the closed-form Jacobi profile to 2e-9.
</p>

```sel
elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)
elastica via newton disc th: cheb(20) quad 48
```

<p align="center">
  <a href="catenoid/"><img src="catenoid/catenoid.png" width="860" alt="Catenoid area against the Goldschmidt landmarks, and the necking cross-sections"></a><br>
  <b><a href="catenoid/">catenoid</a></b> — the soap film between two rings, swept across the Goldschmidt exchange to the existence limit; past it the witness refuses the aliased number and names the quadrature.<br>Check: the closed-form area and profile to 1e-4, H<sub>c</sub> = 1.3255, H<sub>g</sub> = 1.0554.
</p>

```sel
catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)
catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
```

<p align="center">
  <a href="allencahn/"><img src="allencahn/allencahn.png" width="860" alt="The frustrated Allen-Cahn bridge, its conjugate twin, and the wall against the 1D tanh profile"></a><br>
  <b><a href="allencahn/">allencahn</a></b> — two phases forced to meet: the bridge is certified positive-definite, and the bare double well's u = 0 saddle is refused by name.<br>Check: the conjugate program agrees to 1e-12, and the wall matches the 1D tanh profile within 10%.
</p>

```sel
ac = @[v: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )
  where u(x, y) = (x^2 - y^2) + (1.0 - x^2) * (1.0 - y^2) * v(x, y)
ac via lbfgs(500) >> newton disc v: cheb(18, 18) quad 28
```

<p align="center">
  <a href="routes/"><img src="routes/routes.png" width="860" alt="Three stable routes around three hills, and the seed that slid out of its class"></a><br>
  <b><a href="routes/">routes</a></b> — homotopy classes as starts: one functional, four seeded selections, three stable routes.<br>Check: an independent descent gains less than 6e-3 on each survivor, and the unstable class's escape is pinned, not narrated.
</p>

```sel
north = @[h: R -> R]
  int[x: 0.0..1.0] ((wl + V(x, y(x))) * sqrt(1.0 + yp(x)^2))
  where y(x)  = (2.2 + h(x)) * x * (1.0 - x)
        yp(x) = '[x] y(x)
north via lbfgs(400) >> newton disc h: cheb(28) quad 240
```

<p align="center">
  <a href="geodesic/"><img src="geodesic/geodesic.png" width="860" alt="Geodesics lensed around a hill, and hyperbolic geodesics on their exact circles"></a><br>
  <b><a href="geodesic/">geodesic</a></b> — the metric tensor is the program: a fan of 24 geodesics as one selection; swap one line and the same fan does hyperbolic geometry.<br>Check: scipy's geodesic-ODE solve to 3e-5, and the half-plane's exact circles.
</p>

```sel
geo = @[p: [K, T1, 2]] +[k] +[t] +[a] +[b] g(mid[k, t])[a, b] v[k, t, a] v[k, t, b]
  st p[k, 0, a] = Pa[k, a], p[k, T, a] = Pb[k, a]
  where mid[k, t] = (p[k, t] + p[k, t+1]) / 2
        v[k, t] = p[k, t+1] - p[k, t]
geo via lbfgs
```

<p align="center">
  <a href="paths/"><img src="paths/paths.png" width="860" alt="Terrain with two walls, the cost-to-goal field from one argmax, and the cells A* and Dijkstra settle"></a><br>
  <b><a href="paths/">paths</a></b> — pathfinding as a selection: the cost-to-goal field is one argmax (the LP dual of shortest path), and A*, Dijkstra and a Bellman recurrence are fast ways of reaching it.<br>Check: the recurrence, Dijkstra, scipy's LP solver and A* all agree to 0.0; the argmax lands 5e-5 away.
</p>

```sel
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))      -- Bellman, as a recurrence
field = @+[u: [n, n]] mean(u - u[gi, gj])       -- the same field as one argmax
  st u - up(u) <= c, u - dn(u) <= c, u - lf(u) <= c, u - rt(u) <= c
```

<p align="center">
  <a href="tsp/"><img src="tsp/tsp.png" width="860" alt="The elastic ring annealing onto 40 cities, the tour it reads off beside 2-opt's, and a small instance where it misses the brute-force optimum"></a><br>
  <b><a href="tsp/">tsp</a></b> — the travelling salesman by annealed elastic net: a continuous relaxation of a combinatorial problem, warm-started through 25 shrinking temperatures.<br>Check: 0.4% from 2-opt's best of 20 on 40 cities; against brute force on ten 8-city instances it finds 4 exact optima and misses by up to 20% — the relaxation is not exact, and the captions say so.
</p>

```sel
net = @[y: [M, 2]] b * mean(seg) - a * mean(att)
  where att[i: 0..n-1] = logsumexp(-D[i, :] / (2 k^2))
        seg[j: 0..M-1] = (y[mod(j + 1, M), 0] - y[j, 0])^2 + (y[mod(j + 1, M), 1] - y[j, 1])^2
```

<p align="center">
  <a href="curves/"><img src="curves/curves.png" width="860" alt="Catenary against a cosh, the Fermat ray pinned to the road, and the brachistochrone against the cycloid"></a><br>
  <b><a href="curves/">curves</a></b> — three variational classics, each one argmin over a function unknown.<br>Check: the chain matches the catenary to 1e-8, the bead rides the exact cycloid.
</p>

```sel
time = @[v: R -> R] int[x: 0..1] sqrt((1 + yp(x)^2) / (2 * g * y(x)))
  where y(x)  = y0 * (1 - x) + depth * x + x * (1 - x) * v(x)
        yp(x) = (depth - y0) + (1 - 2 * x) * v(x) + x * (1 - x) * v'(x)
time via newton disc v: cheb(12) quad 64
```

<p align="center">
  <a href="nosecone/"><img src="nosecone/nosecone.png" width="840" alt="Newton's minimal-resistance nose cone: the solved body of revolution with its flat nose disk, cross-sections against the exact 1685 curve, and drag bars where the solve ties the exact answer"></a><br>
  <b><a href="nosecone/">nosecone</a></b> — the oldest problem in the calculus of variations, with the famous flat-nose shoulder solved as a scalar unknown so the kink is a domain edge, not a feature a polynomial must bend around.<br>Check: drag 0.239558 matches scipy quadrature on Newton's exact parametric curve to 1e-4, the flat-nose radius lands on r0 = 0.2037, the profile hugs the exact curve within 2.4e-6, and the 45° shoulder slope emerges rather than being imposed.
</p>

```sel
cone = @[q: R -> R, c: R]
  r0^2 + int[s: 0.0..1.0]
    2.0 * (r0 + (1.0 - r0) * s) * (1.0 - r0) / (1.0 + (yp(s) / (1.0 - r0))^2)
  where r0    = 0.5 * (1.0 + tanh(c))
        y(s)  = H * (1.0 - s) + s * (1.0 - s) * q(s)
        yp(s) = '[s] y(s)

cone via lbfgs(800) >> newton disc q: cheb(64) quad 200
```

<p align="center">
  <a href="swarm/"><img src="swarm/swarm.png" width="760" alt="The swarm crossing: a vortex of 24 collision-constrained trajectories"></a><br>
  <b><a href="swarm/">swarm</a></b> — 24 agents crossing a ring under 15,732 pairwise separation constraints; the crossing becomes a vortex.<br>Check: the closest pair rides exactly on dmin, and scipy's SLSQP agrees to nine digits on a small instance.
</p>

```sel
traj = @[p: [T1, N, 2]] ((+[t] +[i] +[d] (p[t+1, i, d] - p[t, i, d])^2)
         + lam (+[t] +[i] +[d] (p[t+1, i, d] - 2 p[t, i, d] + p[t-1, i, d])^2)) / N
  st p[0, i, d] = P0[i, d],
     p[T, i, d] = P1[i, d],
     +[d] (p[t, i, d] - p[t, j, d])^2 >= dmin2[i, j]
```

## Finance and stochastics

<p align="center">
  <a href="merton/"><img src="merton/merton.png" width="640" alt="Merton's problem three ways: wealth fan under the learned policy, allocation and consumption against the closed form, and the value function"></a><br>
  <b><a href="merton/">merton</a></b> — one stochastic control problem solved in path space, by the HJB equation, and in closed form.<br>Check: the verification theorem says the three must agree, and they do.
</p>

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

<p align="center">
  <a href="wiener/"><img src="wiener/wiener.png" width="860" alt="GBM candles and paths, the learned hedge against Black-Scholes delta, the hedged P&L collapse, and the Kelly point"></a><br>
  <b><a href="wiener/">wiener</a></b> — selections under a Wiener process: a variance-optimal hedge rediscovers Black–Scholes from sampled paths alone.<br>Check: the Kelly bet lands on Merton's closed form, and the learned delta matches Black–Scholes.
</p>

```sel
hedge = @[h: (R, R) -> R, c: R] E[z ~ N(zs, 1)]
          (max(S[T] - K, 0) - c - +[t: 0..T-1] h(t * dt, m(S[t])) * (S[t+1] - S[t]))^2
  where S[t: 0..T] = S[t-1] * (1 + sig * sqrt(dt) * z[t-1]),
        S[0] = 1,
        m(s) = (log(s) + 1) / 2
hedge via lbfgs disc h: cheb(8, 8) samples 2048
```

<p align="center">
  <a href="frontier/"><img src="frontier/frontier.png" width="860" alt="The efficient frontier, long-only frontier, capital market line and tangency portfolio, with the long-only transition map"></a><br>
  <b><a href="frontier/">frontier</a></b> — Markowitz portfolio selection: the frontier traced by one sweep of constrained argmins.<br>Check: every portfolio matches its closed form (KKT, two-fund, tangency), and the long-only mandate matches scipy.
</p>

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
  <a href="kan/"><img src="kan/kan.png" width="860" alt="The three learned KAN edges overlapping sin(pi x), y squared, and an exponential"></a><br>
  <b><a href="kan/">kan</a></b> — a 27-parameter Kolmogorov–Arnold network recovers every part of exp(sin(pi x) + y²) as a readable curve.<br>Check: a sel-free forward pass generalises to 2e-6, and each learned edge matches its formula part with R² > 0.99.
</p>

```sel
cheb(m, s) = cos(m * acos1(s))
layer(C, x)[b, o] = C[o, i, m] * T[b, i, m]
  where T[b: 0..len(x)-1, i: 0..len(C[0])-1, m: 0..len(C[0,0])-1] = cheb(m, tanh(x[b, i]))
net(A, B, x) = layer(B, layer(A, x))[:, 0]

kan = @[A: [1, 2, K], B: [1, 1, K]] mean((net(A, B, X) - y)^2) + 1e-9 * (sum(A^2) + sum(B^2))
kan via lbfgs(8000) start A: A0, B: B0
```

<p align="center">
  <a href="diffusion/"><img src="diffusion/diffusion.png" width="860" alt="Reverse diffusion trajectories resolving noise into the four conditioned sprite classes"></a><br>
  <b><a href="diffusion/">diffusion</a></b> — class-conditional DDPM from a 10-line residual MLP, trained twice: 8×8 pixels, and 32×32 images carried by 64 DCT coefficients.<br>Check: 32/32 samples drawn from pure noise classify as the class they were conditioned on, in both spaces.
</p>

```sel
lin(n, m) ? W[m, n], b[m] = \x. W x + b
res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \x. x + W2 relu(W1 x + b1) + b2

net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout)

fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2) / Dout
fit via adam(0.003, 2000) batch 128
```

<p align="center">
  <a href="stories/"><img src="stories/stories.png" width="860" alt="Held-out loss falling past the n-gram yardsticks, and the same story prompt continued at each checkpoint"></a><br>
  <b><a href="stories/">stories</a></b> — a transformer learns English in minutes: 1.4M parameters on TinyStories, trained as one argmin.<br>Check: the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick.
</p>

```sel
block(dm) = attn(dm, 48, 4) >> ffn(dm, 4 dm)
net = embed(V, 192) >> posenc(L, 192) >> block(192) >> block(192) >> block(192) >> out(192, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 350) batch 64 measure 1024
```

<p align="center">
  <a href="modern/"><img src="modern/modern.png" width="760" alt="Per-head held-out attention with one head locked on j = i-1, and the held-out loss between the bigram bound and the order-2 oracle"></a><br>
  <b><a href="modern/">modern</a></b> — a modern Transformer block: tied embeddings, RoPE, grouped-query attention; one head locks onto exactly j = i−1 (the query itself carries the other half of the order-2 rule).<br>Check: a numpy forward pass agrees to 1e-15, and the rotary scores come out Toeplitz.
</p>

```sel
a[i] = e[i] + +[g, r] Wo[g, r] E[j ~ %[j; sqrt(dk)] (M[i, j] - (qa[g, r, i] . ka[g, j] + qb[g, r, i] . kb[g, j]))] w[g, j]

net = modern(V, 16, DK, 2, 2, 32)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32
```

<p align="center">
  <a href="video/"><img src="video/video.png" width="860" alt="Estimated flow over the clip, prediction error maps, flow error against ground truth, and the rate accounting bars"></a><br>
  <b><a href="video/">video</a></b> — next-frame prediction, the codec example's sequel: Horn and Schunck's 1981 optical-flow energy stated verbatim as a selection over two unknown fields, on a synthetic clip whose true motion is known exactly.<br>Check: SEL matches an independent CG solve to 2.5e-4 px, the flow recovers the true pan to 0.13 px, prediction is worth 19 dB — and the accounting shows dense motion costing more than it saves, while block motion brings the clip to 35% of all-intra.
</p>

```sel
flow = @[u: [n, n], v: [n, n]]
         mean((Ix * u + Iy * v - It)^2)
         + lam * (mean(dr(u)^2) + mean(dc(u)^2) + mean(dr(v)^2) + mean(dc(v)^2))
  where dr(W)[i: 0..n-1, j: 0..n-1] = W[min(i + 1, n - 1), j] - W[i, j]
        dc(W)[i: 0..n-1, j: 0..n-1] = W[i, min(j + 1, n - 1)] - W[i, j]
```

<p align="center">
  <a href="circuit/"><img src="circuit/circuit.png" width="860" alt="Ladder resistance converging to the golden-ratio conjugate, the bridge's diode operating points on Shockley's curve, the rectifier transient against Radau, and the tunnel diode's two co-content wells"></a><br>
  <b><a href="circuit/">circuit</a></b> — four steps into SPICE territory, each one selection: Maxwell's minimum-heat theorem for a resistor ladder, a diode bridge solved as a convex co-content argmin, the rectifier's whole .TRAN as a single function unknown, and a tunnel diode marking where bistability ends the variational story.<br>Check: ladder == nodal solve == continued fraction (1e-10, heading for the golden-ratio conjugate); bridge |KCL| = 6e-11 with scipy's Newton pinned failing from a start the convex argmin shrugs off; rectifier vs stiff Radau 2.1e-3; both tunnel wells on the load line's roots.
</p>

```sel
bridge = @[v: [nf]] 0.5 * sum(gr * (Br v + sr)^2)
       + sum(isat * vt * (exp((Bd v + sd) / vt) - 1) - isat * (Bd v + sd))
```

<p align="center">
  <a href="tline/"><img src="tline/tline.png" width="860" alt="Coax potential from the argmin, the lossy standing wave on its closed form, the single-stub walk to the Smith chart's center, and the broadband match above Fano's floor"></a><br>
  <b><a href="tline/">tline</a></b> — the argmins hiding in the telegrapher's equations: the coax's Z0 as a ratio of two energy argmins (Dirichlet and its magnetostatic dual), the lossy line's steady state as one least-squares selection, single-stub matching walked on an actual Smith chart to its center, and broadband matching as a minimax selection pressed against Fano's integral limit.<br>Check: C and L on the log closed forms (2.2e-9 / 6.7e-11) with LC = mu eps; Z_in on the tanh transformation and the standing wave on the two-wave form (2.2e-16 / 4.2e-16); the stub argmin on the Smith chart's own solution at |Gamma| = 6e-32; the minimax equal to 60-start Nelder-Mead (3.4e-9), above Fano's floor, within the integral budget.
</p>

```sel
match = @[d: R, ls: R]
  ((1 - yr)^2 + yt^2) / ((1 + yr)^2 + yt^2)
  where gr2 = gr * cos(2 * d) + gi * sin(2 * d),
        gi2 = gi * cos(2 * d) - gr * sin(2 * d), ...
```

<p align="center">
  <a href="overdrive/"><img src="overdrive/overdrive.png" width="840" alt="Op-amp diode soft-clipper at three drive levels: output waveforms, virtual-ground error and diode conduction, hysteresis loops, and the odd-only harmonic spectrum"></a><br>
  <b><a href="overdrive/">overdrive</a></b> — a Tube Screamer-style op-amp diode clipper, the whole cycle as one KCL least-squares selection with a periodicity constraint, rendered to a playable note (<a href="overdrive/overdrive.wav">overdrive.wav</a>).<br>Check: the waveform matches scipy's integration of the same ODE to its periodic steady state (~2e-5), the clean gain lands on the RC closed form to 1%, THD climbs 9.4% → 17.9% with drive, and every even harmonic sits at the −100 dB floor.
</p>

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

<p align="center">
  <a href="schmitt/"><img src="schmitt/schmitt.png" width="840" alt="Plain NOT gate vs Schmitt trigger on one slow noisy ramp: the plain gate chatters through the threshold while positive feedback snaps once, and the transfer curves show the bounce loops against a single hysteresis loop"></a><br>
  <b><a href="schmitt/">schmitt</a></b> — a plain inverting gate and a Schmitt trigger on the same slow noisy ramp, both gate ODEs solved whole; the bistable trigger needs a staged solve, seeded with the memoryless gate's solution, to escape a wrong-switch-time local minimum.<br>Check: both waveforms match scipy's integration within 0.05 V, the plain gate's transitions carry >1.5 V of excess travel vs <0.05 V for the trigger, and the trigger switches exactly at its own VT+ = 2.01 V and VT− = 1.29 V.
</p>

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

<p align="center">
  <a href="pll/"><img src="pll/pll.png" width="860" alt="The found phase detectors at three noise levels against the textbook sin and the theory curve -p'/p: as the noise grows, the selected harmonics bend away from sin and onto the theory curve, with the held-out win growing to 6.6%"></a><br>
  <b><a href="pll/">pll</a></b> — a phase-locked loop twice over: the loop gains tuned by differentiating through the whole loop, lock-in included; then the textbook sin detector replaced by four free harmonics across 128 drifting loops, and the calculus bends them onto -p'/p, the optimal detector for the wrapped noise density -- a formula the program is never given.<br>Check: an independent numpy re-simulation re-measures every reported objective to 1e-9, the tuned gains fall as the noise rises, the found detector never loses to sin held out on 30 fresh batches (+1.8% at noise 0.6, +6.6% at 1.0), and it correlates with the theory curve at r > 0.98 where the data constrains it.
</p>

```sel
det(c, x) = c[0] sin(x) + c[1] sin(2 x) + c[2] sin(3 x) + c[3] sin(4 x)

cost(c, q) = (+[t, m] (1 - cos(theta[t, m] - ph[t, m]))) / ((T + 1) * M)
  where ph[t: 0..T] = ph[t-1] + om[t-1] + det(c, y[t-1] - ph[t-1])
        om[t: 0..T] = om[t-1] + q * det(c, y[t-1] - ph[t-1])

best = @[b: [5]] cost([b[0], b[1], b[2], b[3]], b[4])
best via adam(0.003, 200) >> lbfgs start b: [a[0], 0.0, 0.0, 0.0, a[1]]
```

<p align="center">
  <a href="lqr/"><img src="lqr/lqr.png" width="860" alt="The LQR trajectory settling to the origin, and the argmin's control sequence lying exactly on the Riccati dynamic-programming solution"></a><br>
  <b><a href="lqr/">lqr</a></b> — finite-horizon optimal control as one argmin: a double integrator driven to the origin, the trajectory defined by the recurrence so every candidate control sequence is dynamically feasible (single shooting), against the backward Riccati recursion run independently.<br>Check: controls, trajectory and objective match dynamic programming to 8.7e-14 / 1.1e-14 / 2.8e-14; the strictly convex quadratic solves in newton's first step, Hessian certified positive definite.
</p>

```sel
lqr = @[u: [H, 1]]
  (+[t] (x[t+1] . (Q x[t+1]) + u[t] . (R u[t]))) + x[H] . (Qf x[H])
  where x[t: 0..H] = A x[t-1] + B u[t-1], x[0] = x0
```

<p align="center">
  <a href="bec/"><img src="bec/bec.png" width="860" alt="Condensate density with eight vortex cores, superfluid current streamlines circulating around each, and the phase field's 2-pi pinwheels"></a><br>
  <b><a href="bec/">bec</a></b> — a rotating Bose-Einstein condensate: the Gross-Pitaevskii energy over a complex order parameter, with a continuum norm constraint: the seed places eight quantised vortices — one central, seven in a ring — and the minimiser relaxes them; no lower state was found from ten independent layouts.<br>Check: the norm and energy re-measured by trapezoid rule, the walls carry no density (the check that catches a truncating box), and the phase circulation around every core is +1.0000 exactly.
</p>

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

<p align="center">
  <a href="codec/"><img src="codec/codec.png" width="860" alt="Grace Hopper's portrait, the VAE codec's reconstruction, and PCA at the same bit budget, with detail crops"></a><br>
  <b><a href="codec/">codec</a></b> — a VAE trained on one image's own 32x32 patches, shipped decoder and all: the four-line ELBO uses the runtime's reparameterised draws and closed-form KL.<br>Check: the shipped numpy decoder matches SEL's forward pass to 2e-15, and the VAE beats PCA at the same bit budget by 1.0 dB — while the README's accounting keeps the losses: JPEG wins at every size tried, PCA wins on smooth photographic content, and bit allocation wins nothing because the KL already whitened the latents.
</p>

```sel
elbo = @ E[(x, e) ~ Dtr] (sum((g(z) - x)^2) / (2 s2) + +[i: 0..K-1] KL(N(mu[i], sd[i]), N(0, 1)))
  where u = f(x)
        mu = u[0..K-1]
        sd = exp(u[K..2 K - 1] / 2)
        z = mu + sd * e
```

<p align="center">
  <a href="transformer/"><img src="transformer/transformer.png" width="520" alt="The trained attention map"></a><br>
  <b><a href="transformer/">transformer</a></b> — a causal LM in 30 lines; attention finds the one position that matters.<br>Check: beats the bigram bound without beating the oracle (the mask does not leak).
</p>

```sel
net = embed(V, 16) >> posenc(L, 16) >> attn(16, 8) >> ffn(16, 32) >> out(16, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.01, 500) batch 32
```

<p align="center">
  <a href="grpo/"><img src="grpo/grpo.png" width="760" alt="GRPO learning curves and final policy"></a><br>
  <b><a href="grpo/">grpo</a></b> — GRPO in 25 lines; the flat rows where the policy never finds the answer are the sparse-reward story.<br>Check: the surrogate's gradient matches the policy-gradient formula to 1e-12.
</p>

```sel
th[k]     = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0]     = W0
th via adam(0.05, 4) iterations 40

score(W)  = E[c ~ prompts] E[a ~ pi(W, c)] r[c, a]
curve[k]  = score(th[k])
```

<p align="center">
  <a href="zoo/"><img src="zoo/zoo.png" width="760" alt="The post-training zoo frontier"></a><br>
  <b><a href="zoo/">zoo</a></b> — nine post-training methods: eight share one reward-vs-KL frontier, reference-free SimPO sits below it.<br>Check: every preference loss matches an independent scipy optimisation.
</p>

```sel
thRF[k] = @+[W: [zoo_C, zoo_K]] E[c ~ prompts] surRF(W, thRF[k-1], c) - bkl kl(W, c)
thRF[0] = zoo_W0
thRF via adam(0.1, 4) iterations 15
curveRF[k] = score(thRF[k])
```

<p align="center">
  <a href="hello/"><img src="hello/hello.png" width="520" alt="The bigram transition matrix"></a><br>
  <b><a href="hello/">hello</a></b> — the first program: a bigram of Shakespeare, and what it learned.
</p>

```sel
embed(v, d) ? Em[v, d] = \x. Em[x]
lin(n, m) ? W[m, n], b[m] = \x. W x + b
net   = embed(V, 16) >> flat >> lin(128, 256) >> tanh >> lin(256, V)

fit   = @ E[(x, y) ~ Dtr] xent(net x, y[7])    -- the character after the window
fit   via adam(0.003, 4000) batch 256
```

## Solvers and machinery

<p align="center">
  <a href="optimizers/"><img src="optimizers/optimizers.png" width="520" alt="Step rules on the Rosenbrock valley"></a><br>
  <b><a href="optimizers/">optimizers</a></b> — optimizers written in SEL (<code>via rule(step)</code>), raced down the Rosenbrock valley.<br>Check: the SEL sgd rule reproduces <code>via sgd</code> exactly.
</p>

```sel
gd(x, gr)     = x - 0.0015 gr
mom(x, gr, m) = (x - 0.0015 (0.95 m + gr), 0.95 m + gr)
sgn(x, gr, m) = (x - 0.01 sign(0.9 m + gr), 0.9 m + gr)

fit = @[p: [2]] lo(p)
fit via rule(mom) steps 500 start p: p0
```

<p align="center">
  <a href="bilevel/"><img src="bilevel/bilevel.png" width="640" alt="Hyperparameter tuned through an inner solve"></a><br>
  <b><a href="bilevel/">bilevel</a></b> — differentiating <i>through</i> a solver: the ridge penalty tuned by gradient, not a grid.<br>Check: closed forms throughout, and scipy's scalar search lands on the same λ.
</p>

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
