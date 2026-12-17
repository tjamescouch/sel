"""sel-free side of the diffusion example: the four sprite classes, the
noise schedule, the DCT pair for the spectral variant, the reverse
sampler, and a correlation classifier the checks use to ask whether a
conditioned sample actually looks like its class."""
import numpy as np

T = 40
betas = np.linspace(1e-4, 0.25, T)
alphas = 1.0 - betas
alpha_bar = np.cumprod(alphas)

CLASS_NAMES = ["plus", "cross", "box", "ring"]


def time_feat(t_idx):
    tn = t_idx / (T - 1)
    return np.stack([tn, np.sin(np.pi * tn), np.cos(np.pi * tn),
                     np.sin(2.0 * np.pi * tn)], axis=-1)


def make_dct_matrix(n):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    M = np.cos(np.pi * (i + 0.5) * k / n)
    M[0] *= np.sqrt(1.0 / n)
    M[1:] *= np.sqrt(2.0 / n)
    return M


def dct2_truncate(img, k=8):
    D = make_dct_matrix(img.shape[0])
    return (D @ img @ D.T)[:k, :k].reshape(-1)


def idct2_from_truncated(vec, n=32, k=8):
    D = make_dct_matrix(n)
    C = np.zeros((n, n), dtype=np.float32)
    C[:k, :k] = vec.reshape(k, k)
    return D.T @ C @ D


def make_shape(cls, n, rng):
    """One sprite in [-1, 1]^2, randomly shifted by up to 0.10."""
    coords = np.linspace(-1.0, 1.0, n)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    x = xx - rng.uniform(-0.10, 0.10)
    y = yy - rng.uniform(-0.10, 0.10)
    w = 0.24 if n == 8 else 0.18
    if cls == 0:    # plus
        m = ((np.abs(x) < w) & (np.abs(y) < 0.78)) | ((np.abs(y) < w) & (np.abs(x) < 0.78))
    elif cls == 1:  # cross
        r1 = np.abs(x - y) / np.sqrt(2.0)
        r2 = np.abs(x + y) / np.sqrt(2.0)
        m = ((r1 < w) | (r2 < w)) & (np.abs(x) < 0.78) & (np.abs(y) < 0.78)
    elif cls == 2:  # hollow box
        ax = np.maximum(np.abs(x), np.abs(y))
        m = (ax > 0.44) & (ax < 0.80)
    else:           # ring
        r = np.sqrt(x * x + y * y)
        m = (r > 0.42) & (r < 0.78)
    return m.astype(np.float32) * 2.0 - 1.0


def build_training_data(mode, n_rows=8192, seed=42):
    """(Xin, Yeps, scale): noisy inputs with time and class features, the
    true noise, and the DCT normalisation for the spectral mode."""
    rng = np.random.default_rng(seed)
    cls_ids = rng.integers(0, 4, size=n_rows)
    if mode == "8x8":
        x0 = np.stack([make_shape(int(c), 8, rng).reshape(-1) for c in cls_ids])
        scale = 1.0
    else:
        raw = np.stack([dct2_truncate(make_shape(int(c), 32, rng), k=8) for c in cls_ids])
        scale = float(np.std(raw)) + 1e-6
        x0 = raw / scale

    t_idx = rng.integers(0, T, size=n_rows)
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    ab = alpha_bar[t_idx][:, None].astype(np.float32)
    xt = np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * eps
    tf = time_feat(t_idx).astype(np.float32)
    oh = np.eye(4, dtype=np.float32)[cls_ids]
    xin = np.concatenate([xt, tf, oh], axis=1).astype(np.float32)
    return xin, eps, scale


def sample_ddpm(net, cls_id, rng, steps_to_save=()):
    """Reverse diffusion from pure noise, conditioned on a class."""
    x = rng.standard_normal(64).astype(np.float32)
    oh = np.eye(4, dtype=np.float32)[cls_id]
    snaps = {}
    for t in range(T - 1, -1, -1):
        tf = time_feat(np.array([t]))[0].astype(np.float32)
        eps_pred = np.asarray(net(np.concatenate([x, tf, oh])), dtype=np.float32)
        mean = (1.0 / np.sqrt(alphas[t])) * (
            x - (betas[t] / np.sqrt(1.0 - alpha_bar[t])) * eps_pred)
        x = mean + (np.sqrt(betas[t]) * rng.standard_normal(64).astype(np.float32)
                    if t > 0 else 0.0)
        if t in steps_to_save:
            snaps[t] = x.copy()
    return x, snaps


def class_templates(mode, per_class=64, seed=7):
    """Mean sprite per class (pixel space), shift-averaged."""
    rng = np.random.default_rng(seed)
    n = 8 if mode == "8x8" else 32
    return np.stack([
        np.mean([make_shape(c, n, rng) for _ in range(per_class)], axis=0)
        for c in range(4)])


def classify(img, templates):
    """Nearest class by correlation with the templates."""
    flat = img.reshape(-1) - img.mean()
    scores = []
    for tmpl in templates:
        tf = tmpl.reshape(-1) - tmpl.mean()
        scores.append(float(flat @ tf / (np.linalg.norm(flat) * np.linalg.norm(tf) + 1e-9)))
    return int(np.argmax(scores))
