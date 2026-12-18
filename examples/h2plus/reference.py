"""Single source for the h2plus checks: the exact Born-Oppenheimer
benchmark (this problem is separable, so the exact values are known to many
digits), the CODATA inputs, and the conversions to laboratory numbers."""
import numpy as np

# --- the exact Born-Oppenheimer equilibrium (Wind 1965 and successors) -----
E_MIN_EXACT = -0.6026346191   # total energy (electronic + 1/R) at R_e, Hartree
R_E_EXACT = 1.9971933         # equilibrium separation, Bohr radii
E_ATOM = -0.5                 # H + p, far apart

# --- CODATA inputs ---------------------------------------------------------
A0_ANGSTROM = 0.529177210903  # Bohr radius in Angstroms
EH_EV = 27.211386245988       # Hartree in eV
MP_OVER_ME = 1836.15267343
MU_AU = MP_OVER_ME / 2.0      # reduced mass of the two protons, in m_e
CM1_PER_AU = 219474.6313632   # Hartree in cm^-1

# --- measured --------------------------------------------------------------
OMEGA_E_MEASURED = 2321.7     # cm^-1, NIST (Huber & Herzberg), X 2Sigma_g+


def bond_angstrom(r_bohr):
    return r_bohr * A0_ANGSTROM


def binding_ev(e_total):
    """Electronic well depth D_e: H + p at rest minus the molecule."""
    return (E_ATOM - e_total) * EH_EV


def harmonic_cm1(k_au):
    """Harmonic vibrational wavenumber from the curvature k = U''(R_e):
    omega = sqrt(k / mu) in atomic units, converted to cm^-1."""
    return np.sqrt(k_au / MU_AU) * CM1_PER_AU


def fit_curvature(rs, es):
    """Quadratic fit through the energy curve near its minimum: returns
    (k, r_min, e_min) of the fitted parabola."""
    c = np.polyfit(rs, es, 2)
    k = 2.0 * c[0]
    r_min = -c[1] / (2.0 * c[0])
    e_min = np.polyval(c, r_min)
    return k, r_min, e_min
