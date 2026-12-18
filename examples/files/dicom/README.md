# A real CT slice

The ct example's program, unchanged, on a real DICOM image: the slice is
converted from Hounsfield units to attenuation, virtually re-scanned (90
views, 20,000 photons per ray), and reconstructed at 64x64 three ways.
Research demo only, not for clinical use.

```math
\min_{x}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\tfrac{\lambda_2}{2}\|x\|^2\qquad\min_{x\ge 0}\ \tfrac12\sum_{\text{rays}}w\,(Ax-p)^2+\lambda_{\mathrm{TV}}\mathrm{TV}_\epsilon(x),\qquad p=-\log(I/I_0),\ \ w=I/I_0
```

```
pip install pydicom
python examples/files/dicom/run.py      # about a minute on a laptop CPU; writes dicom.png
```

<img src="dicom.png" width="800" alt="A DICOM CT slice and three reconstructions, in a wide and a soft-tissue window">

* The program is [`examples/files/ct/ct.sel`](../ct/ct.sel), byte for byte; only
  the data block changes. The defaults use pydicom's bundled `CT_small.dcm`
  (a chest slice: vertebra, spinal canal, aorta, lung); pass any single-slice
  CT file instead.
* No inverse crime: the sinogram comes from sub-sampled line integrals of the
  full 128x128 slice, not from the 64x64 pixel projector being inverted.
* Checks: `fbp` matches the FFT ramp filter and `ridge` the normal equations
  to 1e-10; `tvct` matches scipy's L-BFGS-B; and the reconstructions order
  TV < ridge < FBP in RMSE (36, 52, 61 HU on the default slice).
* Keep `--size` modest: `A` is dense and memory grows as the fourth power of
  resolution when views scale with it.
