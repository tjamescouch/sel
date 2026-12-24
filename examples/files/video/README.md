# Next-frame prediction, and why video codecs win

The codec example ended with JPEG beating a one-image codec at every size.
Video is where that fight turns around, and the reason is next-frame
prediction: consecutive frames are nearly the same, so a codec sends how
the image *moved* plus a small correction -- the P-frame -- instead of a
new picture. This example builds that temporal layer and accounts for its
bits the same way the codec example did.

The motion estimate is itself an optimization problem, and a very old one:
Horn and Schunck's 1981 optical-flow energy, which `video.sel` states
verbatim as a selection over two unknown fields -- brightness constancy as
the data term, smoothness as the regularizer:

```math
\min_{u,v}\ \overline{\big(I_x\,u+I_y\,v-I_t\big)^2}+\lambda\,\Big(\overline{|\nabla u|^2}+\overline{|\nabla v|^2}\Big)\qquad\text{(Horn--Schunck optical flow)}
```

```sel
flow = @[u: [n, n], v: [n, n]]
         mean((Ix * u + Iy * v - It)^2)
         + lam * (mean(dr(u)^2) + mean(dc(u)^2) + mean(dr(v)^2) + mean(dc(v)^2))
```

```
python examples/files/video/run.py          # ~4 min on a laptop CPU; writes video.png
```

<img src="video.png" width="820" alt="Estimated flow over the clip, prediction error maps, flow error against ground truth, and the rate accounting bars">

The clip is synthesized from the bundled portrait -- a camera pan with one
independently moving block -- so the true motion is known exactly and every
claim below is checked, not illustrated:

* **The solver is held to an independent one.** The same quadratic solved
  by conjugate gradients in numpy agrees with SEL's lbfgs answer to under
  1e-3 px. Three warp-and-relinearize rounds (the classic cure for motion
  beyond the linearization's reach) then land within 0.14 px median of the
  construction's exact flow on the background; the error concentrates on
  the moving block's boundary, where smooth flow is the wrong model --
  the picture shows exactly that.
* **Prediction is worth ~19 dB.** The previous frame predicts the next at
  20.8 dB; warping it by the estimated flow predicts at 39.5 dB -- as well
  as warping by the *true* motion, since the estimate also absorbs
  resampling error. The P-frame's residual costs 21% of an intra frame's
  bits at the same quantization step.
* **Then the accounting bites, again.** Shipped densely (one vector per
  pixel), the flow field costs more bits than prediction saved: the
  "P-frame" totals more than the intra frame. This is the codec example's
  lesson one level up -- the model you ship is part of the rate. The cure
  is the one every real codec uses: one motion vector per 16x16 block,
  which costs *milli*bits per pixel and keeps nearly all the prediction
  gain. The whole 16-frame clip then costs 35% of coding every frame
  fresh (the single pair above does better; occlusion seams at the moving
  block cost a little in every pair).

That one-third is the real answer to "why video codecs win": temporal redundancy
is so large that even 1981's motion model recovers most of it, and the
block trick makes the motion itself nearly free. It is also why the
one-source-codec idea the codec example tested gets another life on video:
a decoder's weight cost that swamped one image amortizes over every frame
of a clip, which is exactly the bet the implicit-video-codec literature
makes. The honest limits stay in view: the flow model fails at motion
boundaries (checked and drawn), rates are ideal-entropy-coder bounds at a
single quantization step, and nothing here does the spatial transform
coding a full codec would add on the residual.

The portrait is the official U.S. Navy photograph of Commodore Grace M.
Hopper by James S. Davis, 20 January 1984 (Naval History and Heritage
Command, NH 96919-KN), in the public domain, as bundled with matplotlib.
