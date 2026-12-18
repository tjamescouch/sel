# The op-amp diode soft-clipper, solved whole as one cycle

*Contributed from a live run (2026-12-17).*

![waveforms, virtual ground and diode current, hysteresis loops, and the odd-order spectrum](overdrive.png)

A Tube Screamer-style overdrive stage: an inverting op-amp with finite
open-loop gain and soft supply rails, a parallel feedback network of Rf,
Cf and antiparallel Shockley diodes. Instead of time-stepping the circuit,
the whole cycle is one selection — the KCL residual at the inverting node,
squared and integrated over the period:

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
```

The unknown is `u = A·v₋`, which keeps the problem O(1) while the virtual
ground sits at millivolts. The `st u(0) = u(1)` line is the part the
contribution needed: without it the KCL residual is zero along a whole
family of transient trajectories — one per starting voltage — and the
solver returns whichever one the start led to (it did: `u(0) ≠ u(1)` by
19% of the swing). The periodicity constraint selects the steady state
the circuit actually plays. `run.py` renders that steady state into
[overdrive.wav](overdrive.wav): the same 220 Hz note clean, overdriven,
and heavily clipped.

## What is checked

- At all three drive levels (0.04, 0.25, 0.50 V) the solve converges with
  the constraint at ~1e-16, and the waveform matches scipy's integration
  of the same KCL ODE to its periodic steady state within 1e-3 of the
  swing (observed ~2e-5 at 0.25 V).
- The clean level is linear with the gain the feedback network predicts:
  not −Rf/Rin, but the closed form |Rf ∥ 1/(jωCf)|/Rin = 3.697, matched
  to 1%, with THD below 0.1%.
- The driven levels distort as stated: THD 9.4% at 0.25 V and 17.9% at
  0.50 V, and the clipper's symmetry shows in the spectrum — every even
  harmonic sits at the −100 dB floor while the odd ones climb.
- The synthesised note's spectrum peaks at 220 Hz, and the overdriven
  note carries the 660 Hz third harmonic the clean one lacks.
