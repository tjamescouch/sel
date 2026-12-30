# X-ray spectrometry by attenuation — and its limits

A nod to an old job. You cannot put a spectrometer in a 120 kVp X-ray
beam's useful life; what you can measure is transmission: an
energy-integrating detector behind 13 aluminium and 10 copper filter
thicknesses, 0.3% noise. This example recovers the spectrum from those
23 readings — and checks **what the data does and does not determine**.
Beam quality (half-value layers, mean energy) is identifiable to a few
parts in a thousand. The tungsten K-line share is not: it follows the
smoothing prior, not the data.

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
fit via lbfgs >> lbfgs >> newton >> newton start p: p0, b: 0.1
```

The truth is a filtered Kramers spectrum (20 µm tungsten
self-filtration, 3 mm inherent aluminium) plus the four tungsten K
lines carrying 10% of the beam energy. The attenuation physics on both
sides — generator and recovery — comes from the NIST mass-attenuation
tables in `reference.py` (Hubbell & Seltzer element tables for Al, Cu,
W, with the tungsten K edge at 69.525 keV kept sharp). The model is
given the continuum ramp and the line *positions*; a free non-negative
profile $p^2$ reshapes the continuum, and $b^2$ scales the lines.

```
python examples/files/xray/make_data.py      # regenerates xray.npz (seed 0)
python examples/files/xray/run.py            # ~30 s; writes xray.png
```

<img src="xray.png" width="900" alt="Left: the true spectrum and two recoveries at different smoothing weights, agreeing on the continuum but disagreeing strongly about the K-line peaks. Right: the 23 transmission readings and the fit, with the first half-value layer marked.">

**What is checked** (`run.py`, pinned in `tests/test_xray.py`):

- Both solves — loose smoothing ($\lambda = 30$) and stiff
  ($\lambda = 10000$) — are converged *and certified*, and both fit
  the transmission data **inside the noise**: rms 0.18% / 0.20%
  against the 0.3% noise, each residual weighted by *its own reading*
  (thick filters transmit 1.5%, so an absolute weight would let their
  misfit hide), and no reading misses by more than 2σ.
- Both recover the beam-quality numbers: first and second half-value
  layer in aluminium to 0.5% / 1%, mean energy to 0.5%.
- **The negative result is a check too**: the recovered K-line energy
  share swings from 0.26 to 0.08 across the two smoothing weights
  (truth: 0.10) while each fit stays inside the noise — a spread of
  0.177, pinned in the test at > 0.15. Transmission measurements
  determine beam quality; they do not measure the characteristic
  lines.

The spectrum's overall scale is fixed by the constraint, not the data —
detector ratios cannot see it — and the equality constraint plus the
O(1) profile parametrization is what lets the Newton stages certify at
every $\lambda$.
