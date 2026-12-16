"""Independent references for codec.sel: the numpy forward pass the codec
actually ships, the PCA codec at the same latent budget (the linear codec a
VAE must beat to justify its nonlinearity), and JPEG at a matched file size."""
import io

import numpy as np
from PIL import Image

PATCH = 32


def load_image(path=None):
    """Grayscale in [0, 1]; the default is matplotlib's bundled portrait of
    Grace Hopper (no download). Pass any photograph -- the codec's economics
    only work out on a large one (see the README's accounting)."""
    if path is None:
        import matplotlib.cbook as cbook
        path = cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)
    return np.asarray(Image.open(path).convert("L"), float) / 255.0


def patches(img, stride):
    H, W = img.shape
    return np.array([img[i:i + PATCH, j:j + PATCH].ravel()
                     for i in range(0, H - PATCH + 1, stride)
                     for j in range(0, W - PATCH + 1, stride)])


def encode(wts, X, k):
    u = np.tanh(X @ wts["enc0.W1"].T + wts["enc0.b1"]) @ wts["enc0.W2"].T + wts["enc0.b2"]
    return u[:, :k], np.exp(u[:, k:] / 2)


def decode(wts, Z):
    return np.tanh(Z @ wts["dec0.V1"].T + wts["dec0.c1"]) @ wts["dec0.V2"].T + wts["dec0.c2"]


def quantize(Z, bits):
    """Uniform per dimension over that dimension's own range (clipping the
    tails was tried and saturates: the clipped percent is exactly the
    high-contrast patches, and no bit depth gets them back). The two range
    floats per dimension ship with the file, counted in run.py; bits are
    counted raw, with no entropy coder, so the rate is conservative."""
    lo = Z.min(0)
    hi = np.maximum(Z.max(0), lo + 1e-9)
    q = np.round((Z - lo) / (hi - lo) * (2 ** bits - 1))
    return q / (2 ** bits - 1) * (hi - lo) + lo


def _qcol(z, b, lo, hi):
    if b == 0:
        return np.full_like(z, (lo + hi) / 2)
    q = np.round((z - lo) / (hi - lo) * (2 ** b - 1))
    return q / (2 ** b - 1) * (hi - lo) + lo


def quantize_alloc(Z, bits_vec):
    """quantize() with a per-dimension bit depth; 0 bits sends nothing and
    reconstructs at mid-range."""
    lo = Z.min(0)
    hi = np.maximum(Z.max(0), lo + 1e-9)
    out = np.empty_like(Z)
    for i, b in enumerate(bits_vec):
        out[:, i] = _qcol(Z[:, i], int(b), lo[i], hi[i])
    return out


def entropy_bits(Z, bits, dc255):
    """The per-patch rate an ideal entropy coder would reach for quantize()'s
    symbols plus the 8-bit DC: the sum of empirical symbol entropies. Raw-bit
    accounting shortchanges the codec against JPEG, whose measured file sizes
    include its Huffman stage; a real arithmetic coder lands within a few
    percent of this bound."""
    lo = Z.min(0)
    hi = np.maximum(Z.max(0), lo + 1e-9)
    syms = np.round((Z - lo) / (hi - lo) * (2 ** bits - 1)).astype(int)
    total = 0.0
    for col in list(syms.T) + [dc255.astype(int).ravel()]:
        p = np.bincount(col) / len(col)
        p = p[p > 0]
        total += float(-(p * np.log2(p)).sum())
    return total


def hull_bits(Z, decode_fn, target, budget, bmax=9):
    """Operational bit allocation: measure each dimension's distortion curve
    through the real decoder with every other dimension at full precision,
    then spend the budget on the concave hull of those curves. The hull's
    multi-bit jumps matter: a first bit reconstructs far from a centred
    dimension's mass and can measure worse than sending nothing, so
    one-bit-at-a-time greedy stalls in that valley and starves dimensions."""
    n, k = Z.shape
    lo = Z.min(0)
    hi = np.maximum(Z.max(0), lo + 1e-9)
    M = np.zeros((k, bmax + 1))
    for i in range(k):
        for b in range(bmax + 1):
            Zt = Z.copy()
            Zt[:, i] = _qcol(Z[:, i], b, lo[i], hi[i])
            M[i, b] = float(np.mean((decode_fn(Zt) - target) ** 2))
    alloc = np.zeros(k, dtype=int)
    while alloc.sum() < budget:
        best = (None, 0, 0.0)
        for i in range(k):
            for db in range(1, min(bmax - alloc[i], budget - alloc.sum()) + 1):
                g = (M[i, alloc[i]] - M[i, alloc[i] + db]) / db
                if g > best[2]:
                    best = (i, db, g)
        if best[0] is None:
            break                                 # no bit helps any more
        alloc[best[0]] += best[1]
    return alloc


def pca_basis(Xtr_c, k):
    return np.linalg.svd(Xtr_c, full_matrices=False)[2][:k]


def pca_codec(Xtr_c, Xev_c, means, k, bits, B=None):
    """The linear codec: top-k principal directions of the training patches,
    coefficients quantized exactly like the VAE's latents."""
    if B is None:
        B = pca_basis(Xtr_c, k)
    return quantize(Xev_c @ B.T, bits) @ B + means


def jpeg_at(img, budget_bits):
    """The largest-quality JPEG of the whole image that fits the budget, or
    None when even quality 1 does not."""
    im = Image.fromarray((img * 255).astype(np.uint8))
    best = None
    for q in range(1, 96):
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=q)
        if buf.tell() * 8 <= budget_bits:
            best = (q, buf.tell() * 8, np.asarray(Image.open(buf), float) / 255.0)
    return best


def psnr(a, b):
    return float(10 * np.log10(1.0 / np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
