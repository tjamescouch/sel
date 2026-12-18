"""Single source for the qbounce checks: the Airy zeros the eigenvalues
must hit, and the CODATA inputs that turn the dimensionless program into
micrometres and pico-electronvolts."""
import numpy as np
from scipy.special import ai_zeros

# -u''/2 + z u on z >= 0 with u(0) = 0 has eigenvalues a_n / 2^(1/3),
# where -a_n are the zeros of the Airy function Ai.
AIRY_ZEROS = -ai_zeros(3)[0]              # 2.33810741, 4.08794944, 5.52055983
EIGS_EXACT = AIRY_ZEROS / 2.0 ** (1.0 / 3.0)

# --- CODATA inputs ---------------------------------------------------------
M_N = 1.67492749804e-27      # neutron mass, kg
G_STD = 9.80665              # standard gravity, m/s^2
HBAR = 1.054571817e-34       # reduced Planck constant, J s
E_CHARGE = 1.602176634e-19   # elementary charge, C (exact)

# One unit of z in the program is (hbar^2 / (m^2 g))^(1/3): the length at
# which the kinetic term u''/2 and the potential term z u balance.
L_M = (HBAR ** 2 / (M_N ** 2 * G_STD)) ** (1.0 / 3.0)
L_UM = L_M * 1e6                          # about 7.40 micrometres


def turning_heights_um(eigs):
    """Classical turning heights E_n / (m g) in micrometres: how high the
    corresponding classical bounce would reach."""
    return np.asarray(eigs) * L_UM


def energies_pev(eigs):
    """The eigenvalues in pico-electronvolts: E_n = eig * m g l."""
    return np.asarray(eigs) * M_N * G_STD * L_M / E_CHARGE * 1e12
