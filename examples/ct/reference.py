"""Phantom, photon noise and independent NumPy/SciPy references for ct.sel.

The sinogram comes from the closed-form line integrals of ellipses, not from
the pixel projector being inverted, so the test does not commit the "inverse
crime" of fitting data with the model that generated it.
"""
import numpy as np
import scipy.optimize as so
import scipy.sparse as sp
import scipy.sparse.linalg as sla

N, VIEWS, I0, EPS, L2, LTV = 48, 30, 5000.0, 1e-6, 6.0, 0.1

# density, centre x, centre y, semi-axis a, semi-axis b, tilt (pixel units)
ELLIPSES = [
    (0.050, 0.0, 0.0, 20.0, 16.0, 0.0),
    (-0.030, -8.0, 1.0, 5.0, 8.5, 0.25),
    (-0.030, 8.0, 1.0, 5.0, 8.5, -0.25),
    (0.045, 0.0, 10.5, 3.2, 3.2, 0.0),
    (0.030, 8.0, 2.0, 1.8, 1.8, 0.0),
    (0.020, 0.0, -9.0, 4.0, 2.5, 0.0),
]


def phantom(n=N, sup=8):
    g = (np.arange(n * sup) + 0.5) / sup - n / 2
    yy, xx = np.meshgrid(g, g, indexing="ij")
    img = np.zeros_like(xx)
    for d, x0, y0, a, b, ph in ELLIPSES:
        u = (xx - x0) * np.cos(ph) + (yy - y0) * np.sin(ph)
        w = -(xx - x0) * np.sin(ph) + (yy - y0) * np.cos(ph)
        img += d * ((u / a) ** 2 + (w / b) ** 2 < 1)
    return img.reshape(n, sup, n, sup).mean(axis=(1, 3))


def radon_exact(th, s):
    p = np.zeros((len(th), len(s)))
    for d, x0, y0, a, b, ph in ELLIPSES:
        r2 = ((a * np.cos(th - ph)) ** 2 + (b * np.sin(th - ph)) ** 2)[:, None]
        t = s[None] - (x0 * np.cos(th) + y0 * np.sin(th))[:, None]
        p += 2 * d * a * b * np.sqrt(np.maximum(r2 - t**2, 0)) / r2
    return p


def make_data(views=VIEWS, i0=I0, seed=0):
    half = int(np.ceil(N / np.sqrt(2))) + 1
    s = np.arange(-half, half + 1.0)
    th = np.arange(views) * np.pi / views
    p = radon_exact(th, s)
    counts = np.random.default_rng(seed).poisson(i0 * np.exp(-p)).astype(float)
    return dict(I=np.maximum(counts, 1), I0=i0, th=th, s=s, c=np.arange(N) - (N - 1) / 2,
                m=N, V=views, l2=L2, ltv=LTV, eps=EPS)


def projector(d):
    """Sparse pixel-driven projector, assembled by explicit bin splitting."""
    T, rows, cols, vals = len(d["s"]), [], [], []
    yy, xx = np.meshgrid(d["c"], d["c"], indexing="ij")
    for v, th in enumerate(d["th"]):
        pos = (xx * np.cos(th) + yy * np.sin(th)).ravel() - d["s"][0]
        k = np.floor(pos).astype(int)
        f = pos - k
        for kk, w in ((k, 1 - f), (k + 1, f)):
            rows.append(v * T + kk); cols.append(np.arange(N * N)); vals.append(w)
    return sp.csr_matrix(tuple([np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))]),
                         shape=(len(d["th"]) * T, N * N))


def fbp(d, A):
    """Ramp filter by zero-padded FFT, then backproject."""
    p = -np.log(d["I"] / d["I0"])
    T = p.shape[1]; M = 4 * T
    n = np.fft.fftfreq(M, 1 / M)
    odd = np.abs(n) % 2 == 1
    h = np.where(n == 0, 0.25, 0.0)
    h[odd] = -1 / (np.pi * n[odd]) ** 2
    q = np.fft.ifft(np.fft.fft(p, M) * np.fft.fft(h)).real[:, :T]
    return (np.pi / d["V"] * (A.T @ q.ravel())).reshape(N, N)


def ridge(d, A):
    W = sp.diags(d["I"].ravel() / d["I0"])
    p = -np.log(d["I"] / d["I0"]).ravel()
    return sla.spsolve((A.T @ W @ A + d["l2"] * sp.eye(N * N)).tocsc(), A.T @ W @ p).reshape(N, N)


def tv(d, A):
    w = d["I"].ravel() / d["I0"]
    p = -np.log(d["I"] / d["I0"]).ravel()

    def f(x):
        r = A @ x - p
        u = x.reshape(N, N)
        dy, dx = u[1:, :-1] - u[:-1, :-1], u[:-1, 1:] - u[:-1, :-1]
        m = np.sqrt(dx**2 + dy**2 + d["eps"])
        g = np.zeros((N, N))
        g[1:, :-1] += dy / m; g[:-1, 1:] += dx / m; g[:-1, :-1] -= (dx + dy) / m
        return (0.5 * np.sum(w * r * r) + d["ltv"] * m.sum(),
                A.T @ (w * r) + d["ltv"] * g.ravel())

    res = so.minimize(f, np.zeros(N * N), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (N * N),
                      options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-9, maxcor=30))
    return res.x.reshape(N, N), res.fun
