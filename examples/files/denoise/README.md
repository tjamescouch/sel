# The denoising family

Five variational image denoisers — **Tikhonov ($H^1$)**, **Laplacian ($H^2$)**,
**Isotropic Total Variation (ROF)**, **Huber-TV**, and **Robust $L_1$-TV** —
on one shared 48×48 phantom, written in 30 lines of SEL.

```math
\begin{aligned}
\min_{u}\ &\tfrac12\|u-y\|^2+\lambda\,R(u),\qquad R\in\big\{\|\nabla u\|^2,\ \|\Delta u\|^2,\ \textstyle\sum|\nabla u|_\epsilon,\ \sum h_\delta(|\nabla u|_\epsilon)\big\};\qquad\min_u\ \textstyle\sum|u-y|_\epsilon+\lambda\sum|\nabla u|_\epsilon \\
&|a|_\epsilon=\sqrt{|a|^2+\epsilon},\qquad h_\delta(s)=\tfrac{s^2}{2\delta}\ \text{ if }s\le\delta,\ \text{ else }s-\tfrac\delta2\qquad\text{(}\lambda\text{ is set for each)}
\end{aligned}
```

```
python examples/files/denoise/run.py         # ~2.5 s; writes denoise.png
```

<img src="denoise.png" width="900" alt="Five variational denoisers on a ramp, step plateau, and disk corrupted with Gaussian noise and impulse spikes, plus a 1D cross-section profile">

**The one-line-edit thesis.** All five algorithms live in `denoise.sel` and
differ by swapping a single regulariser or data-fidelity term:

* `tikhonov` — $L_2$ data fidelity + $L_2$ gradient (`sum(g2(u))`): damps noise,
  blurs sharp edges.
* `laplacian` — $L_2$ data fidelity + $L_2$ Laplacian (`sum(lapu(u)^2)`):
  preserves linear ramps, rings/overshoots at step edges.
* `tv` — $L_2$ data fidelity + isotropic $L_1$ gradient
  (`sum(sqrt(g2(u) + eps))`): keeps edges razor-sharp, staircases on ramps.
* `huber_tv` — $L_2$ data fidelity + Huber penalty on the gradient norm: sharp
  edges without staircasing on smooth ramps.
* `l1_tv` — $L_1$ data fidelity (`fid1(u)`) + isotropic TV: immune to the
  salt-and-pepper impulse spikes that leave pockmarks in every $L_2$-fidelity
  method.

**Everything is checked.** `tikhonov` and `laplacian` match their exact 2D
DCT-II spectral closed forms to `1e-7`; `tv`, `huber_tv`, and `l1_tv` match an
independent pure-NumPy/SciPy L-BFGS-B solve to `1e-10` in objective.
