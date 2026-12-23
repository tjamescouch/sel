"""Thin-film colours without SEL: the thickness field, the Airy reflectance at
36 wavelengths, the eye's colour matching functions and the sRGB conversion,
written again in numpy. Nothing here reads thinfilm.sel or its output."""
import numpy as np

N, W, NF, DMAX = 512, 36, 1.33, 1100.0


def thickness(n=N):
    """The film's thickness in nanometres: thinnest at the top, with swirls."""
    u, v = np.meshgrid(np.arange(n) / (n - 1), np.arange(n) / (n - 1), indexing="ij")
    swirl = (0.16 * np.sin(7 * v + 3 * np.sin(5 * u + 2 * v))
             + 0.09 * np.sin(13 * u - 4 * np.cos(6 * v)) + 0.05 * np.sin(23 * v + 9 * u))
    return DMAX * np.maximum(0.0, u ** 1.25 * (1 + swirl) + 0.02 * swirl)


def lobe(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


def matching(lam):
    """CIE 1931 colour matching functions (Wyman, Sloan and Shirley 2013)."""
    xb = (1.056 * lobe(lam, 599.8, 37.9, 31.0) + 0.362 * lobe(lam, 442.0, 16.0, 26.7)
          - 0.065 * lobe(lam, 501.1, 20.4, 26.2))
    yb = 0.821 * lobe(lam, 568.8, 46.9, 40.5) + 0.286 * lobe(lam, 530.9, 16.3, 31.1)
    zb = 1.217 * lobe(lam, 437.0, 11.8, 36.0) + 0.681 * lobe(lam, 459.0, 26.0, 13.8)
    return xb, yb, zb


def reflectance(d, lam):
    """Airy reflectance of a film with air on both sides, at normal incidence."""
    r0 = ((NF - 1) / (NF + 1)) ** 2
    f = 4 * r0 / (1 - r0) ** 2
    s = np.sin(2 * np.pi * NF * np.asarray(d)[..., None] / lam) ** 2
    return f * s / (1 + f * s)


def colours(d):
    """sRGB of a film of thickness d (any shape) in flat white light: [..., 3]."""
    lam = 390.0 + 310.0 * np.arange(W) / (W - 1)
    xb, yb, zb = matching(lam)
    refl = reflectance(d, lam)
    gain = 0.085 * yb.sum()
    x, y, z = (refl * xb).sum(-1) / gain, (refl * yb).sum(-1) / gain, (refl * zb).sum(-1) / gain

    def tone(c):
        return np.clip(c, 0, 1) ** (1 / 2.2)
    return np.stack([tone(3.2406 * x - 1.5372 * y - 0.4986 * z),
                     tone(-0.9689 * x + 1.8758 * y + 0.0415 * z),
                     tone(0.0557 * x - 0.2040 * y + 1.0570 * z)], -1)
