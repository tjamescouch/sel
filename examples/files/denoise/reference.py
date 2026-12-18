"""Independent NumPy/SciPy references for the denoising family:
- synthetic phantom (smooth ramp + step plateau + sharp disk) and noise
- 2D DCT-II closed forms for Tikhonov (H1) and Biharmonic/Laplacian (H2)
- pure-NumPy/SciPy L-BFGS-B reference for TV, Huber-TV, and L1-TV
"""
import numpy as np
import scipy.optimize as so
from scipy.fft import dctn, idctn

PARAMS = dict(
    N=48,
    eps=1e-4,
    delta=0.06,
    lam_h1=1.5,
    lam_h2=2.0,
    lam_tv=0.22,
    lam_l1=0.70,
)


def make_operators(n=PARAMS["N"]):
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0
    DT = D.T
    L = -(D.T @ D)
    return D, DT, L


def make_phantom(n=PARAMS["N"], seed=42):
    xs = np.linspace(0.0, 1.0, n)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    clean = np.zeros((n, n), dtype=np.float64)
    # Smooth linear ramp on the left half
    clean[:, : n // 2] = 0.70 * yy[:, : n // 2]
    # Sharp step plateau on the upper right
    clean[6:20, 27:42] = 0.85
    # Sharp disk on the lower right
    disk = ((xx - 0.72) ** 2 + (yy - 0.72) ** 2) < 0.14**2
    clean[disk] = 0.95

    rng = np.random.default_rng(seed)
    noisy = clean + rng.normal(0.0, 0.055, size=(n, n))
    # Salt-and-pepper impulse outliers (~2.5% of pixels)
    imp_mask = rng.random((n, n)) < 0.025
    noisy[imp_mask] = rng.choice([-0.25, 1.25], size=int(imp_mask.sum()))
    return clean, noisy, imp_mask


def make_data(n=PARAMS["N"], seed=42):
    D, DT, L = make_operators(n)
    clean, noisy, imp_mask = make_phantom(n, seed)
    data = dict(PARAMS, N=n, D=D, DT=DT, L=L, y=noisy)
    return clean, noisy, imp_mask, data


def _dct_eigs(n):
    k = np.arange(n, dtype=np.float64)
    mu = 2.0 * (1.0 - np.cos(np.pi * k / n))
    return mu[:, None] + mu[None, :]


def tikhonov_exact(y, lam_h1=PARAMS["lam_h1"]):
    lam2d = _dct_eigs(y.shape[0])
    yhat = dctn(y, type=2, norm="ortho")
    return idctn(yhat / (1.0 + 2.0 * lam_h1 * lam2d), type=2, norm="ortho")


def laplacian_exact(y, lam_h2=PARAMS["lam_h2"]):
    lam2d = _dct_eigs(y.shape[0])
    yhat = dctn(y, type=2, norm="ortho")
    return idctn(yhat / (1.0 + 2.0 * lam_h2 * lam2d**2), type=2, norm="ortho")


def scipy_denoise(kind, y, D, DT, eps=PARAMS["eps"], delta=PARAMS["delta"],
                  lam_tv=PARAMS["lam_tv"], lam_l1=PARAMS["lam_l1"]):
    """Independent pure-NumPy/SciPy L-BFGS-B reference for nonlinear denoisers."""
    shape = y.shape

    def obj_and_grad(u_flat):
        u = u_flat.reshape(shape)
        ux = D @ u
        uy = u @ DT
        g2 = ux**2 + uy**2
        r = np.sqrt(g2 + eps)

        if kind == "tv":
            diff = u - y
            val = 0.5 * np.sum(diff**2) + lam_tv * np.sum(r)
            g_fid = diff
            w = lam_tv / r
        elif kind == "huber_tv":
            diff = u - y
            quad = r <= delta
            h = np.where(quad, r**2 / (2.0 * delta), r - 0.5 * delta)
            val = 0.5 * np.sum(diff**2) + lam_tv * np.sum(h)
            g_fid = diff
            dh_dr = np.where(quad, r / delta, 1.0)
            w = lam_tv * dh_dr / r
        elif kind == "l1_tv":
            diff = u - y
            rf = np.sqrt(diff**2 + eps)
            val = np.sum(rf) + lam_l1 * np.sum(r)
            g_fid = diff / rf
            w = lam_l1 / r
        else:
            raise ValueError(f"unknown kind: {kind}")

        grad = g_fid + (D.T @ (w * ux)) + ((w * uy) @ DT.T)
        return float(val), grad.ravel()

    res = so.minimize(
        obj_and_grad, y.ravel().copy(), method="L-BFGS-B", jac=True,
        options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-8},
    )
    return res.x.reshape(shape), float(res.fun)
