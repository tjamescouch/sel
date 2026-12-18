"""Single source for the helium checks: the Pekeris benchmark energy,
the measured first ionization energy, and the pair-density quadrature
used by run.py's moments and figure."""
import numpy as np

# nonrelativistic, infinite nuclear mass (Pekeris 1958 / Frankowski &
# Pekeris 1966); the modern value is converged far past these digits
E_PEKERIS = -2.903724377

# E(He+) = -Z^2/2 = -2 exactly, so the first ionization energy is
# chi = E(He+) - E(He)
E_HE_PLUS = -2.0
EH_EV = 27.211386245988          # CODATA 2018
ION_EV_MEASURED = 24.587389011   # NIST ASD, He I ionization energy (eV)
M_ALPHA_OVER_ME = 7294.29954142  # CODATA 2018

R_MEAN_PEKERIS = 0.9295          # <r> per electron, a0 (Pekeris), ~4 digits

# the hydrogen negative ion: bound ONLY through correlation (two
# independent electrons around one proton give -0.5, unbound)
E_H_MINUS = -0.527751            # Pekeris 1962, nonrel, infinite mass
EA_EV_MEASURED = 0.754195        # electron affinity of H, measured (eV)
M_P_OVER_ME = 1836.15267343      # CODATA 2018


def affinity_ev(e_anion):
    """A = E(H) - E(H-) in eV with the proton's reduced-mass factor."""
    mu = 1.0 / (1.0 + 1.0 / M_P_OVER_ME)
    return (-0.5 - e_anion) * EH_EV * mu


def ionization_ev(e_atom):
    """chi = (E(He+) - E(He)) in eV, scaled by the reduced mass: the
    alpha particle is heavy, not infinitely heavy. What this leaves out
    -- mass polarization, relativity, QED -- is the ~7e-4 eV remainder
    against the measured line."""
    mu = 1.0 / (1.0 + 1.0 / M_ALPHA_OVER_ME)
    return (E_HE_PLUS - e_atom) * EH_EV * mu


def pair_density(psi, n_r=90, r_max=4.0, n_u=40):
    """D(r1, r2) = int r1 r2 u psi^2 du over the triangle |r1-r2| <= u
    <= r1+r2, from a callable psi(x, y, z) in perimetric coordinates.
    Returns (r, D) with D symmetric in its two axes."""
    r = np.linspace(1e-3, r_max, n_r)
    R1, R2 = np.meshgrid(r, r, indexing="ij")
    t, wq = np.polynomial.legendre.leggauss(n_u)   # map to [lo, hi]
    lo, hi = np.abs(R1 - R2), R1 + R2
    D = np.zeros_like(R1)
    for k in range(n_u):
        u = lo + (hi - lo) * (t[k] + 1.0) / 2.0
        du = (hi - lo) / 2.0 * wq[k]
        x = -R1 + R2 + u
        y = R1 - R2 + u
        z = R1 + R2 - u
        D += R1 * R2 * u * np.asarray(psi(x, y, z)) ** 2 * du
    return r, D


def radial_moments(r, D):
    """(norm, <r1>) from the pair density by trapezoid quadrature."""
    P = np.trapezoid(D, r, axis=1)           # marginal over r2
    norm = np.trapezoid(P, r)
    mean = np.trapezoid(r * P, r) / norm
    return norm, mean
