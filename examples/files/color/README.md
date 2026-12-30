# Spectral upsampling: a color is three integrals

A renderer stores a surface color as three tristimulus numbers, but
physically-based light transport needs a full reflectance spectrum
R(t) — and infinitely many *metameric* spectra produce the same three
integrals. The standard escape (Meng-style spectral upsampling) is to
pick the smoothest spectrum that is still a real reflectance, bounded
in [0, 1], so the surface stays plausible under lights nobody tested.
That is one selection: a smoothness integral, three integral
equalities, and a collocated box on the function unknown.

```math
\min_{R}\ \int_0^1 R'(t)^2\,dt\quad\text{s.t.}\quad \int \bar x R = X,\ \int \bar y R = Y,\ \int \bar z R = Z,\quad 0 \le R \le 1
```

```
python examples/files/color/run.py            # ~40 s; writes color.png
```

<img src="color.png" width="860" alt="The three color-matching lobes, and three reconstructed reflectance spectra sitting on their closed-form smoothest metamers">

```math
\begin{aligned}
\mathrm{upsample}=\arg\min_{R}\ &\int_0^1 R'(t)^2\,dt \\
\text{s.t.}\quad&\int_0^1\mathrm{cmf}_x(t)\,R(t)\,dt=X_t,\quad\int_0^1\mathrm{cmf}_y(t)\,R(t)\,dt=Y_t,\quad\int_0^1\mathrm{cmf}_z(t)\,R(t)\,dt=Z_t, \\
&R(t)\ge0,\quad R(t)\le1
\end{aligned}
```

```sel
upsample = @[R: R -> R]
  int[t: 0..1] R'(t)^2
  st int[t: 0..1] cmf_x(t) * R(t) = Xt,
     int[t: 0..1] cmf_y(t) * R(t) = Yt,
     int[t: 0..1] cmf_z(t) * R(t) = Zt,
     R(t) >= 0,
     R(t) <= 1
```

Three targets — a coral, a sage, a slate — are each solved by Newton in
~30 iterations with the constraint violation certified below 1e-9. The
check (`reference.py`) is the problem's own closed-form structure: with
the box inactive, the Euler–Lagrange equation says R'' is a combination
of the three lobes, so the exact answer is an affine combination of
their double integrals, fixed by a 4×4 linear solve. Every sel spectrum
matches that curve to ~4e-6 and its smoothness energy to six decimals,
with the recomputed XYZ landing on target to ~1e-7 — and each solved
spectrum is drawn in (an sRGB rendering of) its own target color, which
the checks deliberately do not cover: the lobes are analytic stand-ins
for the CIE curves, so the swatches are illustration, not colorimetry.

The program came from an external AI in a round of challenge trading;
the checks, reference and harness are ours. It is a good first read on
constrained function unknowns: equality constraints can be *integrals
of* the unknown, inequality constraints can be collocated bounds on its
values, and the same `@[R: R -> R]` machinery carries both.
