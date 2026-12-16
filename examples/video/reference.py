"""Independent references for video.sel: a synthetic clip with known
ground-truth motion, Horn-Schunck solved as a quadratic by conjugate
gradients (no SEL, no autodiff), bilinear warping, and the pixel-entropy
rate measure the codec accounting uses."""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.sparse.linalg import LinearOperator, cg


def make_clip(n=192, F=16, pan=(1.3, 0.8), qv=(-0.9, 1.6), blk=48):
    """A camera pan over the bundled portrait with one independently moving
    foreground block. Returns frames, per-frame block masks, and the exact
    backward flow: F[t+1](x) = F[t](x + d), d = pan on background and -qv on
    the block (the pan moves the camera, so content shifts the other way is
    already folded in: the construction makes both signs exact)."""
    import matplotlib.cbook as cbook
    scene = np.asarray(Image.open(cbook.get_sample_data(
        "grace_hopper.jpg", asfileobj=False)).convert("L"), float) / 255.0
    pan, qv = np.asarray(pan, float), np.asarray(qv, float)
    tex = scene[300:300 + blk, 60:60 + blk]
    frames, masks = [], []
    for t in range(F):
        o = np.array([40.0, 40.0]) + t * pan
        rr, cc = np.meshgrid(np.arange(n) + o[0], np.arange(n) + o[1],
                             indexing="ij")
        fr = map_coordinates(scene, [rr, cc], order=1, mode="nearest")
        box = np.array([30.0, 100.0]) + t * qv
        rr, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        tr, tc = rr - box[0], cc - box[1]
        inside = (tr >= 0) & (tr < blk - 1) & (tc >= 0) & (tc < blk - 1)
        vals = map_coordinates(tex, [np.clip(tr, 0, blk - 1),
                                     np.clip(tc, 0, blk - 1)], order=1)
        fr[inside] = vals[inside]
        frames.append(fr)
        masks.append(inside)
    return np.array(frames), np.array(masks), pan, qv


def gt_flow(masks, pan, qv, t):
    n = masks.shape[1]
    d = np.broadcast_to(pan, (n, n, 2)).copy()
    d[masks[t + 1]] = -qv
    return d


def warp(img, d):
    n = img.shape[0]
    rr, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return map_coordinates(img, [rr + d[..., 0], cc + d[..., 1]], order=1,
                           mode="nearest")


def hs_terms(I1, I2):
    Ix, Iy = np.gradient(I1)
    return Ix, Iy, I2 - I1


def hs_cg(Ix, Iy, It, lam=0.02, rtol=1e-9, maxiter=20000):
    """The same quadratic video.sel minimizes, solved by CG on its normal
    equations: data term (Ix u + Iy v - It)^2 and forward-difference
    smoothness, every term a mean."""
    n = Ix.shape[0]
    a = np.stack([Ix, Iy])
    m = n * n

    def diffs(u):
        du = np.zeros_like(u); dv = np.zeros_like(u)
        du[:-1] = u[1:] - u[:-1]
        dv[:, :-1] = u[:, 1:] - u[:, :-1]
        return du, dv

    def diffs_T(du, dv):
        u = np.zeros_like(du)
        u[:-1] -= du[:-1]; u[1:] += du[:-1]
        u[:, :-1] -= dv[:, :-1]; u[:, 1:] += dv[:, :-1]
        return u

    def matvec(x):
        d = x.reshape(2, n, n)
        ad = a[0] * d[0] + a[1] * d[1]
        out = np.stack([a[0] * ad, a[1] * ad]) / m
        for k in range(2):
            out[k] += lam * diffs_T(*diffs(d[k])) / m
        return out.ravel()

    b = np.stack([a[0] * It, a[1] * It]).ravel() / m
    x, info = cg(LinearOperator((2 * m, 2 * m), matvec=matvec), b,
                 rtol=rtol, maxiter=maxiter)
    assert info == 0, f"CG did not converge: {info}"
    return x.reshape(2, n, n).transpose(1, 2, 0)


def block_motion(d, B=16, inv_step=8):
    """What a codec ships: one motion vector per BxB block, quantized.
    Returns the dense (upsampled) field and the quantized block symbols."""
    n = d.shape[0]
    nb = n // B
    db = d[:nb * B, :nb * B].reshape(nb, B, nb, B, 2).mean((1, 3))
    q = np.round(db * inv_step)
    dense = np.repeat(np.repeat(q / inv_step, B, 0), B, 1)
    full = np.zeros_like(d)
    full[:nb * B, :nb * B] = dense
    return full, q


def entropy(x, step=1 / 64):
    """Bits per sample an ideal entropy coder needs for x quantized at a
    fixed step -- comparing signals at the SAME step compares their rates
    at the same worst-case rounding distortion."""
    q = np.round(np.asarray(x) / step).astype(int).ravel()
    p = np.bincount(q - q.min()) / q.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
