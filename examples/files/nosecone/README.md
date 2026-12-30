# Newton's minimal-resistance nose cone (1685), solved with the shoulder as an unknown

*Contributed from a live run (2026-12-17).*

![the solved body of revolution with its flat nose disk, cross-sections against the exact 1685 curve, and the drag bars where the solve ties the exact answer](nosecone.png)

The oldest problem in the calculus of variations: the axially symmetric
body of height H and base radius 1 with the least drag through sparse
particles. Newton's famous answer is not pointed — it has a flat nose
disk that meets the flank in a sharp 45° shoulder.

The contribution solved for the whole profile y(r) as one global
polynomial and fought the solution's own shape: the shoulder kink needed
a curvature regularizer and a monotonicity penalty, developed a needle
dimple on the axis where the integrand vanishes, and still would not
certify (NOT CONVERGED, drag 0.2408). The reformulation makes the
shoulder radius a *scalar unknown* and gives the flank its own mapped
domain, so the kink is a domain edge rather than a feature the
polynomial must bend around — the flat disk's drag is `r0^2` exactly:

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
```

No regularizer, no penalty, no imposed boundary behaviour — and every
famous feature of the 1685 solution comes out of the solve.

## What is checked

- The solve converges and its drag, 0.239558, matches the exact
  solution's 0.239558 (scipy quadrature on Newton's parametric curve)
  to 1e-4; the contributed table's "exact 0.2391" was trapezoid error
  in its own reference, not a gap in the solve.
- The flat nose radius lands on the exact r0 = 0.2037 within 1e-3, and
  the whole profile hugs the exact curve within 2.4e-6.
- Newton's 45° shoulder condition is found, not imposed: the flank
  leaves the disk with slope dy/dr = −1.005.
- It beats the textbook alternatives, whose drags are their own checks:
  the sharp cone's analytic 1/(1+H²) = 0.3077 and the parabolic ogive's
  0.2558.
