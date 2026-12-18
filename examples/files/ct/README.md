# Computed tomography

Beer-Lambert, the Radon transform, filtered backprojection and the argmin that
replaces it, in one SEL file. 48x48 pixels, 30 views, 5,000 photons per ray.

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

```
python examples/files/ct/run.py         # about 30 s on a laptop CPU; writes ct.png
```

<img src="ct.png" width="800" alt="Phantom, sinogram and four reconstructions">

* The sinogram is the closed-form line integral of ellipses plus Poisson noise,
  not the output of the projector being inverted.
* The projector matches a sparse NumPy build; `fbp` matches an FFT ramp filter;
  `ridge` matches the normal equations; `tvct` matches scipy's L-BFGS-B.
* Both penalties were tuned for RMSE on a different noise draw of this phantom.
* `A` is stored densely, views x bins x pixels. That is fine here and grows as
  the fourth power of resolution, so a clinical size needs a matrix-free projector.
* The same program, unchanged, reconstructs a real DICOM slice in
  [`examples/files/dicom`](../dicom/README.md).
