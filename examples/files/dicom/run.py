"""Virtually re-scan a DICOM CT slice and reconstruct it with the ct
example's program, unchanged -- only the data is new.

    python examples/files/dicom/run.py [slice.dcm] [--size 64] [--views 90]
                                 [--photons 20000] [--no-plot]

A DICOM CT image is already reconstructed, so setup converts Hounsfield
units to attenuation, projects the full-resolution slice (with a
sub-sampled line integral, not the projector the program inverts), adds
Poisson noise, and reconstructs on a coarser grid. The slice is treated as
the whole object. Needs pydicom; defaults to its bundled CT_small.dcm.
Research demo only, not for clinical use.
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pydicom
from pydicom.data import get_testdata_file

import reference
import sel

here = pathlib.Path(__file__).parent
MU_WATER = 0.0193      # per mm, near 70 keV


def load(path):
    d = pydicom.dcmread(path)
    hu = d.pixel_array * float(d.RescaleSlope) + float(d.RescaleIntercept)
    n = min(hu.shape)
    r, c = (hu.shape[0] - n) // 2, (hu.shape[1] - n) // 2
    return np.maximum(hu[r:r + n, c:c + n], -1000.0), float(d.PixelSpacing[0])


def scan(mu, m, th, s, sub=3):
    """Line integrals of the full-resolution slice, in coarse-pixel units, with
    detector bins of width one. Not the projector that ct.sel inverts."""
    n = mu.shape[0]
    g = ((np.arange(n * sub) + 0.5) / (n * sub) - 0.5) * m
    f = np.repeat(np.repeat(mu, sub, 0), sub, 1).ravel() * (m / (n * sub)) ** 2
    yy, xx = np.meshgrid(g, g, indexing="ij")
    out = np.zeros((len(th), len(s)))
    for v, t in enumerate(th):
        k = np.rint((xx * np.cos(t) + yy * np.sin(t)).ravel() - s[0]).astype(int)
        out[v] = np.bincount(k, weights=f, minlength=len(s))
    return out


def setup(path, m, views, i0, seed=0, l2=12.0, ltv=0.024):
    hu, mm = load(path)
    n = hu.shape[0] // m * m
    hu = hu[:n, :n]
    scale = MU_WATER * mm * n / m                         # water, per coarse pixel
    half = int(np.ceil(m / np.sqrt(2))) + 1
    s, th = np.arange(-half, half + 1.0), np.arange(views) * np.pi / views
    p = scan(scale * (1 + hu / 1000), m, th, s)
    I = np.random.default_rng(seed).poisson(i0 * np.exp(-p)).astype(float)
    data = dict(I=np.maximum(I, 1), I0=float(i0), th=th, s=s, c=np.arange(m) - (m - 1) / 2,
                m=m, V=views, l2=l2, ltv=ltv, eps=1e-8)
    truth = hu.reshape(m, n // m, m, n // m).mean(axis=(1, 3))
    return data, truth, lambda x: 1000 * (np.asarray(x) / scale - 1)


def solve(d):
    prog = sel.Program((here.parent / "ct" / "ct.sel").read_text(), data=d)
    out = {"fbp": np.asarray(prog["fbp"])}
    wit = {}
    for k in ("ridge", "tvct"):
        wit[k] = prog.run(k)
        print(wit[k])
        out[k] = np.asarray(wit[k]["x"])
    return prog, wit, out


def check(d, prog, wit, out, truth, hu):
    A = reference.projector(d)
    x, fun = reference.tv(d, A)
    gap = {"fbp vs FFT": np.max(np.abs(out["fbp"] - reference.fbp(d, A))),
           "ridge vs normal equations": np.max(np.abs(out["ridge"] - reference.ridge(d, A))),
           "tv image vs scipy": np.max(np.abs(out["tvct"] - x)),
           "tv objective vs scipy": abs(wit["tvct"].objective - fun)}
    for k, g in gap.items():
        print(f"{k:<28}{g:.1e}")
        assert g < (1e-4 if k.startswith("tv") else 1e-10), (k, g)
    assert wit["ridge"].converged
    rmse = {k: float(np.sqrt(np.mean((hu(out[k]) - truth) ** 2)))
            for k in ("fbp", "ridge", "tvct")}
    print("rmse", {k: round(v, 1) for k, v in rmse.items()}, "HU")
    assert rmse["tvct"] < rmse["ridge"] < rmse["fbp"]
    return rmse


def draw(out, truth, hu, rmse):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"fbp": "Filtered backprojection", "ridge": "argmin, ridge",
              "tvct": "argmin, TV, x >= 0"}
    rec = {"DICOM slice, resampled": truth,
           **{titles[k]: hu(out[k]) for k in ("fbp", "ridge", "tvct")}}
    label = {titles[k]: rmse[k] for k in rmse}
    fig, ax = plt.subplots(2, 4, figsize=(13, 7), dpi=150, layout="constrained")
    for j, (k, r) in enumerate(rec.items()):
        for i, (lo, hi, nm) in enumerate(((-1000, 1000, "wide"), (-160, 240, "soft tissue"))):
            ax[i, j].imshow(r, cmap="gray", vmin=lo, vmax=hi)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, 0].set_ylabel(f"{nm} window\n{lo} to {hi} HU")
        ax[0, j].set_title(k + (f"\nRMSE {label[k]:.0f} HU" if k in label else ""))
    fig.savefig(here / "dicom.png")
    print("wrote dicom.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dicom", nargs="?", default=get_testdata_file("CT_small.dcm"))
    a.add_argument("--size", type=int, default=64)
    a.add_argument("--views", type=int, default=90)
    a.add_argument("--photons", type=float, default=2e4)
    a.add_argument("--l2", type=float, default=12.0)
    a.add_argument("--ltv", type=float, default=0.024)
    a.add_argument("--no-plot", action="store_true")
    o = a.parse_args()
    d, truth, hu = setup(o.dicom, o.size, o.views, o.photons, l2=o.l2, ltv=o.ltv)
    t0 = time.time()
    prog, wit, out = solve(d)
    rmse = check(d, prog, wit, out, truth, hu)
    print(f"[{time.time() - t0:.0f} s]")
    if not o.no_plot:
        draw(out, truth, hu, rmse)
