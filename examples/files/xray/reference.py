"""Single source for the xray example: the NIST mass-attenuation tables,
the log-log interpolation, and the spectrum summaries (half-value layers,
mean energy, line share) that both the generator and the checks use.

mu/rho in cm^2/g from the NIST X-Ray Mass Attenuation Coefficients
element tables (Hubbell & Seltzer),
physics.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z{13,29,74}.html,
copied verbatim 10-150 keV; the tungsten K edge at 69.525 keV keeps its
below/above rows.  Densities are the nominal 2.699, 8.96, 19.30 g/cm^3."""
import numpy as np

# (energy keV, mu/rho cm^2/g)
AL = [(10.0, 2.623e1), (15.0, 7.955e0), (20.0, 3.441e0), (30.0, 1.128e0),
      (40.0, 5.685e-1), (50.0, 3.681e-1), (60.0, 2.778e-1), (80.0, 2.018e-1),
      (100.0, 1.704e-1), (150.0, 1.378e-1)]
CU = [(10.0, 2.159e2), (15.0, 7.405e1), (20.0, 3.379e1), (30.0, 1.092e1),
      (40.0, 4.862e0), (50.0, 2.613e0), (60.0, 1.593e0), (80.0, 7.630e-1),
      (100.0, 4.584e-1), (150.0, 2.217e-1)]
W = [(10.0, 9.691e1), (10.2068, 9.201e1), (10.2068 + 1e-6, 2.334e2),
     (10.8548, 1.983e2), (11.5440, 1.689e2), (11.5440 + 1e-6, 2.312e2),
     (11.8186, 2.268e2), (12.0998, 2.065e2), (12.0998 + 1e-6, 2.382e2),
     (15.0, 1.389e2), (20.0, 6.573e1), (30.0, 2.273e1), (40.0, 1.067e1),
     (50.0, 5.949e0), (60.0, 3.713e0), (69.525, 2.552e0),
     (69.525 + 1e-6, 1.123e1), (80.0, 7.810e0), (100.0, 4.438e0),
     (150.0, 1.581e0)]
RHO = {"al": 2.699, "cu": 8.96, "w": 19.30}
TABLE = {"al": AL, "cu": CU, "w": W}

# tungsten K lines, keV, with nominal relative intensities
LINES_KEV = np.array([57.981, 59.318, 67.244, 69.067])
LINES_REL = np.array([0.58, 1.00, 0.33, 0.085])


def mu(elem, e_kev):
    """Linear attenuation coefficient in 1/mm at e_kev, log-log
    interpolated through the table (edges stay sharp: the duplicated
    edge energies differ by 1e-6 keV)."""
    t = TABLE[elem]
    es = np.log(np.array([a for a, _ in t]))
    ms = np.log(np.array([b for _, b in t]))
    out = np.exp(np.interp(np.log(np.asarray(e_kev, dtype=float)), es, ms))
    return out * RHO[elem] / 10.0          # cm^2/g * g/cm^3 -> 1/cm -> 1/mm


def detector_signal(e, w, s, elem, t_mm):
    """Energy-integrating detector behind t_mm of elem: sum S(E) E dE
    attenuated.  e in keV, w quadrature weights, s the spectrum."""
    att = np.exp(-np.outer(np.atleast_1d(t_mm), mu(elem, e)))
    return att @ (s * e * w)


def hvl(e, w, s, elem, which=1, hi=40.0):
    """First (or second) half-value layer in mm of elem for spectrum s,
    measured on the detector signal, by bisection."""
    s0 = float(detector_signal(e, w, s, elem, 0.0)[0])
    target = s0 / 2.0 if which == 1 else s0 / 4.0
    lo_t, hi_t = 0.0, hi
    for _ in range(80):
        mid = 0.5 * (lo_t + hi_t)
        if float(detector_signal(e, w, s, elem, mid)[0]) > target:
            lo_t = mid
        else:
            hi_t = mid
    first = 0.5 * (lo_t + hi_t)
    if which == 1:
        return first
    return first - hvl(e, w, s, elem, which=1, hi=hi)


def mean_energy(e, w, s):
    return float(np.sum(e * e * w * s) / np.sum(e * w * s))


def line_share(e, w, s_total, s_lines):
    """Fraction of the beam's energy carried by the lines."""
    return float(np.sum(e * w * s_lines) / np.sum(e * w * s_total))
