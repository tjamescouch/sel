# Class-conditional diffusion, twice, from one 10-line denoiser

![Reverse diffusion resolving noise into the four sprite classes](diffusion.png)

**One DDPM denoiser in pure sel, used two ways.** The network is a
residual MLP whose whole definition is:

```math
\min_{\theta}\ \mathbb E_{(x_t,\,t),\,\varepsilon}\ \tfrac{1}{D}\big\|\varepsilon_\theta(x_t,t)-\varepsilon\big\|^2
```

```
lin(n, m) ? W[m, n], b[m] = \x. W x + b
res(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \x. x + W2 relu(W1 x + b1) + b2
net = lin(Din, 128) >> res(128) >> res(128) >> lin(128, Dout)
fit = @ E[(x, y) ~ Dtr] sum((net(x) - y)^2) / Dout
```

It learns to predict the noise added to a sprite (`+`, `×`, `□`, `○`,
randomly shifted) at a random step of a 40-step schedule, given time
features and a class one-hot. Python then runs the standard reverse
DDPM loop through `p.fn("net")` — sampling is inference, so it stays
outside the argmin, like the transformer example's generation loop.

The same `ddpm.sel` trains both variants, seconds each on a laptop:

- **8×8 pixel space** (above): the signal is the image. Loss 0.103.
- **32×32 spectral space** (below): the signal is the top 8×8 block of
  the image's 2D DCT, so 64 learned dimensions carry a 1024-pixel
  image. Loss 0.090.

![Spectral-space diffusion at 32x32 from 64 DCT coefficients](spectral.png)

Contributed from a live run (2026-12-17).

## Run it

```
python examples/files/diffusion/run.py
```

## What is checked

`reference.py` is sel-free numpy — the sprites, the schedule, the DCT
pair, the reverse sampler, and a correlation classifier:

- **Training reaches the reported loss.** Full-data fixed-noise
  objective below 0.13 (pixel) and 0.12 (spectral); observed 0.103
  and 0.090.
- **Conditioning works.** 32 samples per variant, drawn from pure
  noise, 8 per class: at least 28 must classify (by correlation
  against shift-averaged class templates) as the class they were
  conditioned on. Observed: 32/32 on both variants.
- The spectral decode is exercised by the same check: a sample only
  classifies correctly after `idct2_from_truncated` rebuilds the
  32×32 image from the 64 sampled coefficients.

## Pointers

- `ddpm.sel` — the denoiser and its fit; the diffusion mathematics
  lives in the data (`build_training_data`) and the sampler
  (`sample_ddpm`), both in `reference.py`.
- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*
  (2020) — the schedule and reverse update this follows.
