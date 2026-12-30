# A phase-locked loop, and the detector it should have had

![The found phase detectors against theory](pll.png)

Two experiments on one loop. **Tune** (`pll.sel`): choose the loop
gains `kp, ki` by differentiating through the whole loop, lock-in
included -- more noise selects lower gains, a narrower and slower
loop. **Search** (`detector.sel`): replace the textbook `sin` detector
with four free harmonics across 128 drifting loops at once, and the
calculus bends the detector into `-p'/p` -- the locally optimal
detector for the wrapped noise density, a formula the program is never
given. The win over `sin` grows with the noise: +0.0%, +1.8%, +6.6%
held out on 30 fresh batches.

The detector `sin(e)` is the negative gradient of `1 - cos(e)`, so the
proportional path of a PLL is online gradient descent on phase
mismatch with `kp` as the learning rate -- tuning a PLL and tuning an
optimizer are the same selection.

`pll.sel`, the **tune** experiment:

```math
\begin{aligned}
\mathrm{tune}&=\arg\min_{k\in\mathbb R^2,\ k\ge0}\ \frac1T\sum_{t=0}^{T}e(k_0,k_1)_t^2,\qquad e(k_p,k_i)_t=\mathit{th}_t-\mathit{ph}_t,\qquad\mathit{th}_t=0.8+0.05\,t \\
\mathit{ph}_t&=\mathit{ph}_{t-1}+\mathit{om}_{t-1}+k_p\sin(\mathit{th}_{t-1}+\mathit{nz}_{t-1}-\mathit{ph}_{t-1}),\qquad \mathit{ph}_0=0 \\
\mathit{om}_t&=\mathit{om}_{t-1}+k_i\sin(\mathit{th}_{t-1}+\mathit{nz}_{t-1}-\mathit{ph}_{t-1}),\qquad \mathit{om}_0=0
\end{aligned}
```

`detector.sel`, the **search** experiment (its `best`):

```math
\mathrm{best}=\arg\min_{c,\,q}\ \frac{1}{(T{+}1)M}\sum_{t,m}\big(1-\cos(\theta_{t,m}-\phi_{t,m})\big),\quad\phi_{t+1}=\phi_t+\omega_t+d_c(y_t-\phi_t),\ \omega_{t+1}=\omega_t+q\,d_c(y_t-\phi_t),\ \phi_0=\omega_0=0,\quad d_c(x)=\textstyle\sum_{k=1}^{4}c_k\sin kx
```

```sh
python run.py
```

## What is checked

- The tuned gains fall as the noise rises, in both `kp` and `ki`, and
  the noise-0.2 solve lands at the pinned transcript (kp 0.2296,
  ki 0.0152, objective 0.01120).
- Every objective sel reports -- the three tuned loops, the three sin
  baselines and the three found detectors -- is re-measured by an
  independent numpy re-simulation of the loop (`reference.py`), to 1e-9.
- Held out on 30 fresh batches, the found detector's MEAN cost never
  loses to `sin`'s (individual batches can differ by a hair at low
  noise), and wins by >1% at noise 0.6 and >4% at noise 1.0.
- Where the data constrains it, the found detector correlates with the
  theory curve `-p'/p` at r > 0.98 AND more closely than `sin` does by
  the same formula -- sin alone scores 0.989 at noise 0.6, so the
  comparative is what separates them.

A rediscovery, not a discovery: the found detector recovers known
theory. At low noise the harmonics are unconstrained outside the
errors that actually occur, so the plot clips to the seen range.
