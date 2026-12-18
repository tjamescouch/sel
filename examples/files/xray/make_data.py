"""Generate the transmission measurements for the xray example.

Truth: a 120 kVp tungsten-anode spectrum -- Kramers continuum shaped by
20 um of anode self-filtration and 3 mm of inherent aluminium
filtration, plus the four tungsten K lines carrying 10% of the beam
energy. An energy-integrating detector reads it behind 0..20 mm of
aluminium and 0..6 mm of copper; every reading gets 0.3% multiplicative
noise (seed 0). The attenuation physics comes from the NIST tables in
reference.py -- the same tables the recovery model is given.

Writes xray.npz: the energy grid, the model's building blocks (Kramers
ramp, tungsten attenuation vector, line profile), the detector kernels,
the noisy normalized measurements, and the truth summaries the checks
compare against.

    python examples/files/xray/make_data.py
"""
import pathlib

import numpy as np

import reference

here = pathlib.Path(__file__).parent
rng = np.random.default_rng(0)

E0 = 120.0                                   # kVp
E = np.arange(12.0, E0 + 0.5, 1.0)           # keV grid, K = 109
K = E.size
W_Q = np.ones(K)                             # unit weights on the 1 keV grid

# --- truth ---------------------------------------------------------------
kram = np.clip(E0 - E, 0.0, None) / E        # Kramers continuum ~ (E0-E)/E
selfabs = np.exp(-reference.mu("w", E) * 0.020)     # 20 um anode path
inherent = np.exp(-reference.mu("al", E) * 3.0)     # 3 mm Al
cont = kram * selfabs * inherent

lines = np.zeros(K)
for e_line, rel in zip(reference.LINES_KEV, reference.LINES_REL):
    lines += rel * np.exp(-0.5 * ((E - e_line) / 0.6) ** 2)
lines *= inherent                            # the lines are filtered too
LINE_SHARE = 0.10                            # of the beam's energy
lines *= LINE_SHARE / (1.0 - LINE_SHARE) * np.sum(E * W_Q * cont) / np.sum(E * W_Q * lines)
truth = cont + lines

# --- measurements --------------------------------------------------------
T_AL = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0])
T_CU = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
SIGMA = 0.003

m_al = reference.detector_signal(E, W_Q, truth, "al", T_AL)
m_cu = reference.detector_signal(E, W_Q, truth, "cu", T_CU)
m_al = m_al / m_al[0] * (1.0 + SIGMA * rng.standard_normal(T_AL.size))
m_cu = m_cu / m_cu[0] * (1.0 + SIGMA * rng.standard_normal(T_CU.size))

# --- what the model is given --------------------------------------------
# detector kernels: KA[i, k] = exp(-mu_Al(E_k) t_i) E_k w_k
KA = np.exp(-np.outer(T_AL, reference.mu("al", E))) * (E * W_Q)
KC = np.exp(-np.outer(T_CU, reference.mu("cu", E))) * (E * W_Q)
muw = reference.mu("w", E) * 0.001           # per um of tungsten
line_profile = lines / np.max(lines)         # shape only; share is unknown

np.savez(
    here / "xray.npz",
    E=E, W_Q=W_Q, kram=kram * inherent, muw=muw, lines=line_profile,
    KA=KA, KC=KC, m_al=m_al, m_cu=m_cu, t_al=T_AL, t_cu=T_CU, sigma=SIGMA,
    truth=truth, truth_cont=cont,
    truth_hvl1=reference.hvl(E, W_Q, truth, "al", 1),
    truth_hvl2=reference.hvl(E, W_Q, truth, "al", 2),
    truth_mean=reference.mean_energy(E, W_Q, truth),
    truth_share=reference.line_share(E, W_Q, truth, lines),
)
print(f"wrote {here / 'xray.npz'}: K={K} grid, {T_AL.size}+{T_CU.size} readings, "
      f"HVL1={reference.hvl(E, W_Q, truth, 'al', 1):.3f} mm Al, "
      f"mean={reference.mean_energy(E, W_Q, truth):.2f} keV, "
      f"line share={reference.line_share(E, W_Q, truth, lines):.3f}")
