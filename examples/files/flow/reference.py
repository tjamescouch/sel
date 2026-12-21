"""The independent reference for the flow example: the same Navier-Stokes
flow by a different method. FFTs, the flux form div(u w), and plain RK4 with
viscosity inside the step.

Plain numpy, no SEL, no JAX -- it shares no solver code with flow.sel.
"""
import numpy as np


def run(w0, nu, dt, steps, m):
    """The vorticity after `steps` steps from `w0` (rows y, columns x),
    keeping wavenumbers up to `m` in each direction."""
    n = len(w0)
    f = np.fft.fftfreq(n, 1 / n)
    kx, ky = f[None, :], f[:, None]
    k2 = kx ** 2 + ky ** 2
    inv = np.where(k2 > 0, 1 / np.where(k2 > 0, k2, 1), 0)
    keep = 1.0 * ((abs(kx) <= m) & (abs(ky) <= m))

    def real(z):
        return np.fft.ifft2(z).real

    def rhs(w):
        psi = w * inv
        u, v, o = real(1j * ky * psi), real(-1j * kx * psi), real(w)
        flux = 1j * kx * np.fft.fft2(u * o) + 1j * ky * np.fft.fft2(v * o)
        return -keep * flux - nu * k2 * w

    w = np.fft.fft2(w0) * keep
    for _ in range(steps):
        a = rhs(w)
        b = rhs(w + dt / 2 * a)
        c = rhs(w + dt / 2 * b)
        d = rhs(w + dt * c)
        w = w + dt / 6 * (a + 2 * b + 2 * c + d)
    return real(w)
