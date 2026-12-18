"""Single source for the hydrogen checks: the closed-form values in atomic
units, the CODATA inputs, and the conversions that turn the solved pure
numbers into experimental ones.  run.py imports everything from here so no
caption carries a number this file cannot reproduce."""
import numpy as np

# --- exact values (infinite nuclear mass, non-relativistic), atomic units ---
E_1S = -0.5                   # ground-state energy
E_2S = -0.125                 # 2s energy
E_STARK2 = -9.0 / 4.0         # second-order energy in a unit field
ALPHA_POL = 4.5               # polarizability  alpha = -2 E2 = 9/2, exactly
PI_PSI0_SQ = 1.0              # pi |psi_1s(0)|^2 = 1

# --- CODATA 2018 inputs: everything the conversions are allowed to use -----
EH_EV = 27.211386245988       # Hartree in eV
A0_M = 0.529177210903e-10     # Bohr radius in metres
MP_OVER_ME = 1836.15267343    # proton-to-electron mass ratio
G_P = 5.5856946893            # proton g-factor
G_E = 2.00231930436           # electron g-factor magnitude
MU0 = 1.25663706212e-6        # vacuum permeability
MU_B = 9.2740100783e-24       # Bohr magneton, J/T
MU_N = 5.0507837461e-27       # nuclear magneton, J/T
H_PLANCK = 6.62607015e-34     # Planck constant, J s (exact)
HC_EV_NM = 1239.84198433      # h c in eV nm

# --- the measured values the derived numbers are held against -------------
ION_EV_MEASURED = 13.598434599702   # ionization energy of H (CODATA)
LYMAN_NM_MEASURED = 121.567         # Lyman-alpha vacuum wavelength, nm
HF_MHZ_MEASURED = 1420.405751768    # the 21 cm hydrogen line, MHz


def mu_over_me():
    """Reduced mass of the electron-proton pair over the electron mass."""
    return 1.0 / (1.0 + 1.0 / MP_OVER_ME)


def ionization_ev(e1s):
    """Ionization energy in eV from the solved ground-state energy.
    The reduced-mass factor is the finite nuclear mass; what remains
    (~1.5e-4 eV) is relativity and QED, which the Schrodinger equation
    does not contain."""
    return -e1s * EH_EV * mu_over_me()


def lyman_alpha_nm(e1s, e2s):
    """Lyman-alpha wavelength in nm from the solved 1s and 2s energies
    (the 2s and 2p levels are degenerate at this order)."""
    return HC_EV_NM / ((e2s - e1s) * EH_EV * mu_over_me())


def hyperfine_mhz(pi_psi0_sq, anomalous=True):
    """The 21 cm line from the solved density at the proton: the Fermi
    contact splitting  dE = (2/3) mu0 g_e mu_B g_p mu_N |psi(0)|^2,
    with |psi(0)|^2 evaluated at the reduced-mass Bohr radius.  With
    anomalous=False the electron g-factor is the Dirac value 2: the
    ~1.6 MHz the line moves is the electron's anomalous moment."""
    ge = G_E if anomalous else 2.0
    a_mu = A0_M / mu_over_me()            # reduced-mass Bohr radius
    psi0_sq = pi_psi0_sq / (np.pi * a_mu ** 3)
    de = (2.0 / 3.0) * MU0 * ge * MU_B * G_P * MU_N * psi0_sq
    return de / H_PLANCK / 1e6


def polarizability_a3(alpha_au):
    """Static dipole polarizability volume in cubic Angstroms."""
    return alpha_au * (A0_M * 1e10) ** 3
