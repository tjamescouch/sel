"""Thin-film interference: the colours of a soap film in white light, from the
film's thickness at every pixel. Checked against the same physics written
again in numpy (reference.py, sel-free) and against two things known about
real films: a film much thinner than a wavelength is black, and the first
bright band is where the film is a quarter of a wavelength thick.

    python examples/files/thinfilm/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve(n=reference.N):
    p = sel.load(here / "thinfilm.sel")
    if n != reference.N:
        p = p.edit(n=f"n = {n}")
    rgb = np.stack([np.asarray(p.eval(c), float) for c in ("red", "green", "blue")], -1)
    return rgb, np.asarray(p.eval("d"), float)


def check(rgb, d):
    n = d.shape[0]
    # 1. the thickness field and the colours, against numpy
    d_ref = reference.thickness(n)
    rgb_ref = reference.colours(d_ref)
    print(f"{n} by {n}: thickness 0 to {d.max():.0f} nm; "
          f"max |sel - numpy| thickness {np.abs(d - d_ref).max():.1e} nm, "
          f"colour {np.abs(rgb - rgb_ref).max():.1e}")
    assert np.abs(d - d_ref).max() < 1e-9
    assert np.abs(rgb - rgb_ref).max() < 1e-9

    # 2. a film much thinner than a wavelength reflects nothing: black
    thin = d < 5.0
    print(f"where the film is under 5 nm ({thin.mean():.1%} of the picture) "
          f"the brightest channel is {rgb[thin].max():.3f}")
    assert thin.any() and rgb[thin].max() < 0.2

    # 3. the first bright band: reflectance at wavelength lam peaks where the
    #    film is lam / (4 nf) thick. For green light, 550 nm, that is 103 nm.
    lam = np.array([550.0])
    ds = np.linspace(1.0, 200.0, 2000)
    peak = ds[reference.reflectance(ds, lam)[:, 0].argmax()]
    print(f"green light reflects most from a film {peak:.1f} nm thick "
          f"(a quarter wave: {550.0 / (4 * reference.NF):.1f} nm)")
    assert abs(peak - 550.0 / (4 * reference.NF)) < 0.2

    # 4. and there the film looks near-white, not coloured: all three channels high
    band = np.abs(d - 550.0 / (4 * reference.NF)) < 3.0
    low = rgb[band].min(axis=0)
    print(f"in that band the channels are at least {np.round(low, 2)}: the silvery white")
    assert low.min() > 0.8
    return rgb


def draw(rgb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    fig, (ax, bar) = plt.subplots(1, 2, figsize=(7.4, 6.6), dpi=160,
                                  gridspec_kw={"width_ratios": [12, 1]})
    ax.imshow(rgb, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_title("A soap film in white light: thinnest at the top", fontsize=10.5)
    ds = np.linspace(0.0, reference.DMAX, 600)
    bar.imshow(reference.colours(ds)[:, None, :], aspect="auto",
               extent=(0, 1, reference.DMAX, 0))
    bar.set_xticks([])
    bar.yaxis.tick_right()
    bar.set_ylabel("thickness, nm", fontsize=8)
    bar.yaxis.set_label_position("right")
    bar.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(here / "thinfilm.png", facecolor=fig.get_facecolor())
    print(f"wrote {here / 'thinfilm.png'}")


if __name__ == "__main__":
    draw(check(*solve()))
