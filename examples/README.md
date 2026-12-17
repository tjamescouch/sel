# The SEL example gallery

Every example is a small SEL program, a `run.py` that solves it and checks it
against an independent reference (numpy, scipy, closed forms, RK45, finite
differences, a DST spectral solve), and at most one picture, drawn from the
solved program. Click through for the program and the story.

New here? **Start with [hello](hello/)** — the first program, a bigram of
Shakespeare, and what it learned. A folder holds `<name>.sel` (the program),
`run.py` (`setup` / `solve` / `check` / `draw`, with `--no-plot` to skip the
picture), `reference.py` where the independent implementation is big enough to
name (imported by both `run.py` and the example's test, so there is exactly
one copy of it), `README.md`, and the picture.

```
python examples/make_images.py        # regenerate every picture and verify each one landed (~5 min)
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

<p align="center">
  <a href="maxwell/"><img src="maxwell/maxwell.png" width="820" alt="The light cone of a radiating dipole, and its E and B fields"></a><br>
  <b><a href="maxwell/">maxwell</a></b> — Maxwell's equations in tensor form: the field of a radiating dipole as one spacetime least-squares selection.<br>Check: the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away.
</p>

<p align="center">
  <a href="choreo/"><img src="choreo/choreo.png" width="520" alt="The figure-eight"></a><br>
  <b><a href="choreo/">choreo</a></b> — three bodies, one curve: the figure-eight as a strict local minimum of the action, seed-selected.<br>Fourier coefficients as unknowns; Newton, integrated without sel, keeps the bodies on the curve to 2e-6.
</p>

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

<p align="center">
  <a href="blowup/"><img src="blowup/blowup.png" width="860" alt="Three discrete self-similar blow-up modes and eigenvalues, the finite-time collapse, and the space-time singularity cone"></a><br>
  <b><a href="blowup/">blowup</a></b> — finite-time blow-up of u<sub>t</sub> = u<sub>xx</sub> + u³: profile and quantized eigenvalue solved jointly.<br>Check: every mode matches RK45 shooting (the bell to 7e-13).
</p>

<p align="center">
  <a href="nls3d/"><img src="nls3d/nls3d.png" width="860" alt="Three branches of the 3D NLS self-similar collapse profile with their nonlinear eigenvalues, and the physical-space wave collapse"></a><br>
  <b><a href="nls3d/">nls3d</a></b> — 3D supercritical NLS collapse: the complex profile and both nonlinear eigenvalues in one selection, three branches from three starts.<br>Check: each branch is confirmed by independent RK45 shooting (to 2.8e-8).
</p>

<p align="center">
  <a href="stokes/"><img src="stokes/stokes.png" width="520" alt="Stokes flow"></a><br>
  <b><a href="stokes/">stokes</a></b> — least dissipation <code>st div(u) = 0</code>: a constraint on a continuum.<br>Check: exact to 2e-9.
</p>

<p align="center">
  <a href="trefoil/"><img src="trefoil/trefoil.png" width="520" alt="The charged trefoil"></a><br>
  <b><a href="trefoil/">trefoil</a></b> — the potential of a charged knot: 3-D Poisson as an energy argmin.<br>Check: a DST spectral solve.
</p>

<p align="center">
  <a href="pendulum/"><img src="pendulum/pendulum.png" width="520" alt="Pendulum phase portrait"></a><br>
  <b><a href="pendulum/">pendulum</a></b> — an ODE as an argmin.<br>Check: RK45 dots on every curve.
</p>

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

## Geometry and motion

<p align="center">
  <a href="schwarz/"><img src="schwarz/schwarz.png" width="860" alt="Schwarz P and Neovius triply periodic minimal surfaces found by minimising extracted area"></a><br>
  <b><a href="schwarz/">schwarz</a></b> — differentiable marching tetrahedra, no lookup table: minimise the area of the extracted surface and triply periodic minimal surfaces come out; two starts find Schwarz P and Neovius.<br>Check: an explicit welded triangulation agrees on the area, P lands on the published 2.345103, and the Euler characteristics give the published genera 3 and 9.
</p>

<p align="center">
  <a href="dualcontour/"><img src="dualcontour/dualcontour.png" width="520" alt="Dual contouring of a cube minus a ball, one vertex per cell"></a><br>
  <b><a href="dualcontour/">dualcontour</a></b> — an isosurface as one argmin: every cell's vertex is the least-squares point of its crossing-edge tangent planes (dual contouring).<br>Check: every vertex sits on the field's zero set, and the edge-degeneracy sliders are counted, not hidden.
</p>

<p align="center">
  <a href="transport/"><img src="transport/transport.png" width="860" alt="Displacement interpolation carrying @ into lambda"></a><br>
  <b><a href="transport/">transport</a></b> — entropic optimal transport by its concave dual: 4,000 duals against a 3.96-million-entry kernel in ~2 s.<br>Check: matches a log-domain Sinkhorn fixed point entrywise.
</p>

```sel
plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
```

<p align="center">
  <a href="geodesic/"><img src="geodesic/geodesic.png" width="860" alt="Geodesics lensed around a hill, and hyperbolic geodesics on their exact circles"></a><br>
  <b><a href="geodesic/">geodesic</a></b> — the metric tensor is the program: a fan of 24 geodesics as one selection; swap one line and the same fan does hyperbolic geometry.<br>Check: scipy's geodesic-ODE solve to 3e-5, and the half-plane's exact circles.
</p>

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

<p align="center">
  <a href="swarm/"><img src="swarm/swarm.png" width="760" alt="The swarm crossing: a vortex of 24 collision-constrained trajectories"></a><br>
  <b><a href="swarm/">swarm</a></b> — 24 agents crossing a ring under 15,732 pairwise separation constraints; the crossing becomes a vortex.<br>Check: the closest pair rides exactly on dmin, and scipy's SLSQP agrees to nine digits on a small instance.
</p>

## Finance and stochastics

<p align="center">
  <a href="merton/"><img src="merton/merton.png" width="640" alt="Merton's problem three ways: wealth fan under the learned policy, allocation and consumption against the closed form, and the value function"></a><br>
  <b><a href="merton/">merton</a></b> — one stochastic control problem solved in path space, by the HJB equation, and in closed form.<br>Check: the verification theorem says the three must agree, and they do.
</p>

<p align="center">
  <a href="wiener/"><img src="wiener/wiener.png" width="860" alt="GBM candles and paths, the learned hedge against Black-Scholes delta, the hedged P&L collapse, and the Kelly point"></a><br>
  <b><a href="wiener/">wiener</a></b> — selections under a Wiener process: a variance-optimal hedge rediscovers Black–Scholes from sampled paths alone.<br>Check: the Kelly bet lands on Merton's closed form, and the learned delta matches Black–Scholes.
</p>

<p align="center">
  <a href="frontier/"><img src="frontier/frontier.png" width="860" alt="The efficient frontier, long-only frontier, capital market line and tangency portfolio, with the long-only transition map"></a><br>
  <b><a href="frontier/">frontier</a></b> — Markowitz portfolio selection: the frontier traced by one sweep of constrained argmins.<br>Check: every portfolio matches its closed form (KKT, two-fund, tangency), and the long-only mandate matches scipy.
</p>

## Learning

<p align="center">
  <a href="kan/"><img src="kan/kan.png" width="860" alt="The three learned KAN edges overlapping sin(pi x), y squared, and an exponential"></a><br>
  <b><a href="kan/">kan</a></b> — a 27-parameter Kolmogorov–Arnold network recovers every part of exp(sin(pi x) + y²) as a readable curve.<br>Check: a sel-free forward pass generalises to 2e-6, and each learned edge matches its formula part with R² > 0.99.
</p>

<p align="center">
  <a href="diffusion/"><img src="diffusion/diffusion.png" width="860" alt="Reverse diffusion trajectories resolving noise into the four conditioned sprite classes"></a><br>
  <b><a href="diffusion/">diffusion</a></b> — class-conditional DDPM from a 10-line residual MLP, trained twice: 8×8 pixels, and 32×32 images carried by 64 DCT coefficients.<br>Check: 32/32 samples drawn from pure noise classify as the class they were conditioned on, in both spaces.
</p>

<p align="center">
  <a href="stories/"><img src="stories/stories.png" width="860" alt="Held-out loss falling past the n-gram yardsticks, and the same story prompt continued at each checkpoint"></a><br>
  <b><a href="stories/">stories</a></b> — a transformer learns English in minutes: 1.4M parameters on TinyStories, trained as one argmin.<br>Check: the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick.
</p>

<p align="center">
  <a href="modern/"><img src="modern/modern.png" width="760" alt="Per-head held-out attention with one head locked on j = i-1, and the held-out loss between the bigram bound and the order-2 oracle"></a><br>
  <b><a href="modern/">modern</a></b> — a modern Transformer block: tied embeddings, RoPE, grouped-query attention; one head locks onto exactly j = i−1 (the query itself carries the other half of the order-2 rule).<br>Check: a numpy forward pass agrees to 1e-15, and the rotary scores come out Toeplitz.
</p>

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
  <b><a href="bec/">bec</a></b> — a rotating Bose-Einstein condensate: the Gross-Pitaevskii energy over a complex order parameter, with a continuum norm constraint, nucleates eight quantised vortices — one central, seven in a ring, the true state at this rotation.<br>Check: the norm and energy re-measured by trapezoid rule, the walls carry no density (the check that catches a truncating box), and the phase circulation around every core is +1.0000 exactly.
</p>

```sel
bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -3.5..3.5, y: -3.5..3.5] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -3.5..3.5, y: -3.5..3.5] (u(x, y)^2 + v(x, y)^2) = 1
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

<p align="center">
  <a href="grpo/"><img src="grpo/grpo.png" width="760" alt="GRPO learning curves and final policy"></a><br>
  <b><a href="grpo/">grpo</a></b> — GRPO in 25 lines; the flat rows where the policy never finds the answer are the sparse-reward story.<br>Check: the surrogate's gradient matches the policy-gradient formula to 1e-12.
</p>

<p align="center">
  <a href="zoo/"><img src="zoo/zoo.png" width="760" alt="The post-training zoo frontier"></a><br>
  <b><a href="zoo/">zoo</a></b> — nine post-training methods: eight share one reward-vs-KL frontier, reference-free SimPO sits below it.<br>Check: every preference loss matches an independent scipy optimisation.
</p>

<p align="center">
  <a href="hello/"><img src="hello/hello.png" width="520" alt="The bigram transition matrix"></a><br>
  <b><a href="hello/">hello</a></b> — the first program: a bigram of Shakespeare, and what it learned.
</p>

## Solvers and machinery

<p align="center">
  <a href="optimizers/"><img src="optimizers/optimizers.png" width="520" alt="Step rules on the Rosenbrock valley"></a><br>
  <b><a href="optimizers/">optimizers</a></b> — optimizers written in SEL (<code>via rule(step)</code>), raced down the Rosenbrock valley.<br>Check: the SEL sgd rule reproduces <code>via sgd</code> exactly.
</p>

<p align="center">
  <a href="bilevel/"><img src="bilevel/bilevel.png" width="640" alt="Hyperparameter tuned through an inner solve"></a><br>
  <b><a href="bilevel/">bilevel</a></b> — differentiating <i>through</i> a solver: the ridge penalty tuned by gradient, not a grid.<br>Check: closed forms throughout, and scipy's scalar search lands on the same λ.
</p>

## Not pictured

* [`programs.sel`](programs.sel), [`learning.sel`](learning.sel) — the core
  battery: least squares, ridge + tuning, SVM, k-means, an oscillator BVP,
  MLP classification, attention, games, MPC, and more; run them with
  [`run_examples.py`](run_examples.py), checked in `tests/test_runtime.py`.
* [`rosetta.sel`](rosetta.sel) — one of each surface form, for the printer
  round-trip.
* [`compiled/`](compiled/) — the standalone JAX that `sel compile` emits for
  the battery, kept readable on purpose.
