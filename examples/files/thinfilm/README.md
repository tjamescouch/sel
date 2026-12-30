# Thin-film interference: the colours of a soap film

![A soap film in white light, black at the top, then white, amber, purple, blue and pastel bands](thinfilm.png)

Light reflects off the front and the back of a soap film. The two reflections
interfere, and which wavelengths survive depends on how thick the film is. A
draining film is thinnest at the top: black there, then silvery white, amber,
purple and blue, washing out to pastel pink and green as it thickens. That is
the order a real film shows, and the strip on the right is the same colours
against thickness.

```math
R(\lambda, d) = \frac{F \sin^2\delta}{1 + F \sin^2\delta},\qquad \delta = \frac{2\pi\, n_f\, d}{\lambda},\qquad F = \frac{4 r_0}{(1 - r_0)^2},\quad r_0 = \left(\frac{n_f-1}{n_f+1}\right)^2
```

There is no selection in this program: it is the physics, evaluated at 36
wavelengths for each of 262,144 pixels, and then the eye.

```math
\begin{aligned}
\mathrm{refl}_{ijw}&=\frac{F\,s}{1+F\,s},\qquad s=\sin^2\!\Big(\frac{2\pi\,n_f\,d_{ij}}{\mathrm{lam}_w}\Big) \\
\mathit{Yc}_{ij}&=\frac{1}{\mathrm{gain}}\sum_{w=0}^{W-1}\mathrm{refl}_{ijw}\,\mathrm{ybar}_w
\end{aligned}
```

```
refl[i: 0..n-1, j: 0..n-1, w: 0..W-1] = F s / (1.0 + F s)
  where s = sin(2.0 pi nf d[i, j] / lam[w])^2
Yc[i: 0..n-1, j: 0..n-1] = (+[w: 0..W-1] refl[i, j, w] ybar[w]) / gain
```

## Run it

```
python examples/files/thinfilm/run.py
```

A few seconds.

## What is checked

`reference.py` is sel-free numpy: the thickness field, the reflectance, the
colour matching functions and the sRGB conversion written again.

- **The same colours.** The thickness agrees with numpy's to 1.5e-12 nm and
  every channel of every pixel to 2.6e-13.
- **A film much thinner than a wavelength is black.** Where the film is under
  5 nm the brightest channel is 0.11.
- **The first bright band is a quarter of a wavelength thick.** Green light
  (550 nm) reflects most from a film 103.3 nm thick; a quarter wave in soapy
  water is 103.4 nm. In that band all three channels are above 0.8: the
  silvery white above the colours.

## What it is not

- The thickness is invented (a gradient with sine swirls), not a simulated
  draining film.
- Light arrives straight on, so the colours do not change with the viewing
  angle, and the light is flat white, not daylight.
- `gain` is an exposure chosen by eye; 6.6% of channel values clip to 1 in the
  white band.
- The agreement with numpy says SEL evaluated these formulas as written. It
  does not compare them with colours measured from a film.

## A thing to know about the program

`u^1.25 * (1.0 + swirl)` has a `*` in it on purpose. Two fields written side
by side are a matrix product, as `A U` is in [turing](../turing); `*` is the
product element by element. Both fields here are square, so the matrix
product would run without an error and draw the wrong picture.

## Pointers

- `thinfilm.sel`: the picture is `n` by `n`; `W` wavelengths are sampled from
  390 to 700 nm; `nf` is the refractive index of soapy water and `dmax` the
  thickness scale in nanometres. `d` is the thickness: `u` runs down the film
  and `v` across it, the film drains so it is thinnest at the top, and `swirl`
  stirs it. `refl` is zero at zero thickness, the black film at the top of a
  real one. `gain` sets the exposure: a perfect mirror would be `1 / gain`.
  `d` is the thickness in nanometres; `refl` the reflectance;
  `xbar`, `ybar`, `zbar` the eye's colour matching functions as sums of
  lopsided Gaussians (Wyman, Sloan and Shirley 2013); `red`, `green`, `blue`
  the picture.
