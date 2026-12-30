# Why a plain NOT gate bounces on a slow edge, and how positive feedback fixes it

*Contributed from a live run (2026-12-17).*

![noisy ramp through both gates, the rising transition zoomed, and the transfer curves: the plain gate's bounce loops against the Schmitt trigger's single hysteresis loop](schmitt.png)

One slow noisy triangle ramp drives two versions of the same inverting
gate: a plain one (`beta = 0`, a single threshold at Vref) and a Schmitt
trigger (`beta = 0.22`, positive feedback moves the reference with the
output). Both are first-order gate ODEs, solved whole over the cycle as
least-squares residual selections:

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

The contributed run had both solves NOT CONVERGED, with the trigger
overshooting the rail, and read it as a global-Chebyshev boundary. It
was two separate, smaller things. The plain gate just needed resolution:
its `tau = 0.014` edges fall mid-domain where Chebyshev points are
sparsest; `cheb(128)` converges too, but its waveform sits 0.064 V from
scipy, outside the example's 0.05 V check, with about 70x the residual
-- accuracy is what `cheb(256)` buys. The
trigger's failure was *not* resolution — at every discretization it sat
in the same wrong-switch-time local minimum, because a bistable
residual landscape has one basin per switching history. The cure is
staging: solve the memoryless gate first and seed the trigger with its
solution (`start={"h": plain.coefficients}`). From there it converges in
seconds to the true trajectory.

## What is checked

- Both solves converge, and both waveforms match scipy's rtol 1e-10
  integration of the same gate ODEs within 0.05 V of the 3.3 V swing.
- The chatter is measured, not eyeballed: over each transition window
  the plain gate's output carries more than 1.5 V of excess travel
  (total variation minus the net swing), the trigger's less than 0.05 V.
- The trigger switches where its own thresholds say: at its two mid-rail
  crossings the input sits on VT+ = 2.01 V (output falling) and
  VT− = 1.29 V (output rising), within the ripple it rode in on, while
  both of the plain gate's crossings happen near the single Vref.

The same contribution asked for a `clamp(x, lo, hi)` builtin after
hitting `unknown name 'clamp'` in companion circuit work; it is now in
the prelude.
