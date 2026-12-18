"""The independent side of the bell: a finite-difference Sturm-Liouville
eigensolve for the loaded string, the mode-shaped starting guesses, and the
additive synthesis that turns solved frequencies into sound."""
import wave

import numpy as np
from numpy.polynomial import chebyshev as Ch
from scipy.linalg import eigh_tridiagonal


def rho(x, bead):
    return 1.0 - bead * np.cos(2.0 * np.pi * x)


def fd_eigs(bead, n=4000, k=3):
    """-u'' = omega^2 rho u on (0, 1), u(0) = u(1) = 0, by symmetrised
    finite differences: the generalized problem A u = omega^2 B u with
    B = diag(rho) becomes an ordinary tridiagonal one for B^1/2 u."""
    x = np.linspace(0.0, 1.0, n + 2)[1:-1]
    h = x[1] - x[0]
    r = rho(x, bead)
    d = 2.0 / h ** 2 / r
    e = -1.0 / h ** 2 / np.sqrt(r[:-1] * r[1:])
    vals, vecs = eigh_tridiagonal(d, e, select="i", select_range=(0, k - 1))
    modes = vecs / np.sqrt(r[:, None])          # back to u from B^1/2 u
    # rho-normalise, and fix the sign so the largest lobe is positive
    for j in range(k):
        m = modes[:, j]
        m /= np.sqrt(np.trapezoid(r * m * m, x))
        if m[np.argmax(np.abs(m))] < 0:
            m *= -1.0
        modes[:, j] = m
    return np.sqrt(vals), x, modes


def cheb01(f, deg=27):
    """Chebyshev coefficients of f on [0, 1], in the unknowns' own basis."""
    return Ch.chebinterpolate(lambda s: f((s + 1) / 2), deg)


def mode_seed(k, deg=27):
    """A start for mode k: sin(k pi x) divided by the pinned-ends bubble
    (smooth -- the zeros cancel), so bubble(v) starts as the uniform mode."""
    return cheb01(
        lambda x: np.sqrt(2) * np.sin(k * np.pi * x)
        / np.maximum(x * (1.0 - x), 1e-9), deg)


def synth_pluck(omegas, pluck_amps, f0=220.0, sr=44100, dur=2.2, decay=1.8):
    """Additive synthesis: each solved partial at f0 * omega_k / omega_1,
    amplitude from the mode shape at the pluck point, exponential decay."""
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    ratios = [w / omegas[0] for w in omegas]
    y = np.zeros_like(t)
    for k, (r, a) in enumerate(zip(ratios, pluck_amps)):
        env = np.exp(-t * (decay * (1.0 + 0.4 * k)))
        y += a * env * np.sin(2.0 * np.pi * (f0 * r) * t)
    y *= np.minimum(t / 0.008, 1.0)              # a 8 ms attack
    return y, ratios


def pluck_amps(modes, xs, pluck_x=0.23):
    i = int(np.argmin(np.abs(xs - pluck_x)))
    return [max(0.18, abs(m[i])) / (k + 1) ** 0.35 for k, m in enumerate(modes)]


def save_wav(path, signal, sr=44100):
    peak = np.max(np.abs(signal)) + 1e-9
    pcm = np.int16(np.clip(signal / peak * 0.88, -1.0, 1.0) * 32767)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def spectrum_peaks(y, sr=44100, k=3, fmax=1200.0):
    """The k strongest spectral peaks of a synthesised note, in Hz."""
    n = len(y)
    mag = np.abs(np.fft.rfft(y * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mag[freqs > fmax] = 0.0
    peaks = []
    for _ in range(k):
        i = int(np.argmax(mag))
        peaks.append(freqs[i])
        lo, hi = max(0, i - 50), i + 50          # clear ~17 Hz around it
        mag[lo:hi] = 0.0
    return sorted(peaks)
