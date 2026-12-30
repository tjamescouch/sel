# A codec tuned to one image

Can a VAE written in SEL compress one picture? Train `codec.sel` on the
image's own 32x32 patches, ship the decoder with the file, and count every
bit honestly. The ELBO is four lines: reparameterised draws are the
runtime's fixed-noise sample average (`z = mu + sd * e` with `e` a data
column), and `KL(N, N)` is the closed-form builtin.

```math
\min_{\theta,\phi}\ \mathbb E_{x,\,\varepsilon}\Big[\tfrac{1}{2\sigma^2}\big\|g_\theta(z)-x\big\|^2+\sum_i\mathrm{KL}\big(\mathcal N(\mu_i,\sigma_i)\,\big\|\,\mathcal N(0,1)\big)\Big],\qquad z=\mu_\phi(x)+\sigma_\phi(x)\,\varepsilon
```

```
python examples/files/codec/run.py                 # ~40 s on a laptop CPU; writes codec.png
python examples/files/codec/run.py --image photo.png
```

<img src="codec.png" width="800" alt="Grace Hopper's portrait, the VAE codec's reconstruction, and PCA at the same bit budget, with detail crops">

```math
\begin{aligned}
\mathrm{elbo}&=\arg\min\ \mathbb E_{(x,e)\sim D_{\mathrm{tr}}}\Big[\frac{\sum_p\big(g(z)-x\big)_p^2}{2\,s_2}+\sum_{i=0}^{K-1}\mathrm{KL}\big(\mathcal N(\mu_i,\mathit{sd}_i)\,\big\|\,\mathcal N(0,1)\big)\Big] \\
u&=f(x),\qquad \mu=u_{0..K-1},\qquad \mathit{sd}=e^{u_{K..2K-1}/2},\qquad z=\mu+\mathit{sd}\odot e
\end{aligned}
```

```sel
elbo = @ E[(x, e) ~ Dtr] (sum((g(z) - x)^2) / (2 s2)
                          + +[i: 0..K-1] KL(N(mu[i], sd[i]), N(0, 1)))
  where u = f(x)
        mu = u[0..K-1]
        sd = exp(u[K..2 K - 1] / 2)
        z = mu + sd * e
```

The accounting, on the default image (matplotlib's 512x600 Grace Hopper
portrait, grayscale):

* **Against PCA, the fair fight:** 16 latents x 5 bits + an 8-bit DC per
  patch is 0.082 bpp of payload (the bit depth is picked per image: the
  smallest that costs under half a dB against the unquantised decoder). The VAE reconstructs at 22.71 dB, PCA with
  the same latent count and quantiser at 21.71 dB -- the nonlinearity buys
  **+0.99 dB**. Quantisation costs 0.26 dB; casting the decoder to fp16
  costs nothing measurable.
* **Against JPEG, the honest loss:** the shipped decoder is 1.62 Mbit of
  fp16 weights, which swamps the 26 kbit of latents -- 5.3 bpp all-in, and
  JPEG spends the same budget reaching 53.6 dB. **JPEG wins outright at
  this size.**
* **At the scale the idea was for, measured** (`--image`, a 1587x2381
  Unsplash photograph, not checked in): the weights now amortise -- 0.53
  bpp all-in, with the half-dB rule picking 6 bits -- and the codec reaches
  30.23 dB. But both signs flip against it: **PCA at the same budget gets
  30.42 dB** (smooth photographic content is nearly linear content), and
  **JPEG in the same 2.0 Mbit gets 46.28 dB**. The pipeline works end to
  end; as a codec, "tuned to one image" is not tuned enough to beat either
  the linear subspace or thirty years of DCT engineering. The run reports
  whichever way each comparison lands on your image instead of presuming
  this one.
* The decoder that ships is checked against SEL's own forward pass to
  2e-15.

## Why the run also measures an entropy bound and a bit allocation

Those are the two refinements every real codec has, and neither's value
here is obvious until measured:

* **The entropy bound keeps the JPEG comparison honest in both
  directions.** Our rates count raw bits, but JPEG's measured file sizes
  include its Huffman stage -- so the raw accounting shortchanges this
  codec. The quantized symbols are far from uniform (the latents are
  roughly Gaussian, so the central cells carry most of the mass), and the
  run prints what an ideal entropy coder would reach: **37-38% off the
  latent rate** at identical quality, on both images. A real arithmetic
  coder lands within a few percent of this bound; we report the bound
  rather than shipping a coder.
* **Bit allocation is JPEG's own core trick, and here it wins nothing --
  for a reason worth a check.** JPEG needs a quantization matrix because
  the DCT leaves a variance ladder across coefficients. The run solves the
  operational allocation problem (per-dimension distortion curves measured
  through the real decoder, budget spent on their concave hull -- the hull
  matters, since a dimension's *first* bit can measure worse than sending
  nothing, which strands one-bit-at-a-time greedy) and finds **+0.03 dB**:
  the allocation comes out nearly flat because the ELBO's KL term already
  whitened the latents (stds 0.52..0.70, checked). A VAE learns its bit
  allocation during training; that line of the ELBO is doing JPEG's
  quantization-matrix job.
* Together they produce the one honest win in this example: with entropy
  coding, the **linear** one-image codec's all-in rate drops to where JPEG
  degrades hardest. On the Unsplash photograph above, entropy-coded PCA
  lands at 0.125 bpp with its 30.42 dB, and the best JPEG that fits that
  budget manages 28.51 dB -- **the one-image codec beats JPEG at the bottom
  of the rate curve**, because a 262 kbit basis can live at rates a 1.62
  Mbit network cannot. The run prints this comparison for any `--image`.

The portrait is the official U.S. Navy photograph of Commodore Grace M.
Hopper by James S. Davis, 20 January 1984 (Naval History and Heritage
Command, NH 96919-KN), in the public domain, as bundled with matplotlib.
