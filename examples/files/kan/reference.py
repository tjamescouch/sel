"""sel-free side of the KAN example: the target, the sample generator,
and a numpy forward pass through the learned edge functions, so the
checks never touch sel."""
import numpy as np


def samples(count, offset=0):
    """The .sel file's hash sampler: X in [-1, 1]^2, deterministic.
    offset > 0 gives points the training never saw."""
    r = np.arange(count)[:, None] + offset
    i = np.arange(2)[None, :]
    s = np.sin(12.9898 * r + 78.233 * i + 1) * 43758.5453
    return 2 * (s - np.floor(s)) - 1


def target(X):
    return np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)


def edge(C, s):
    """One learned edge: a Chebyshev series read at tanh(s)."""
    m = np.arange(C.shape[-1])
    return np.cos(m[None, :] * np.arccos(np.clip(np.tanh(s)[:, None], -1, 1))) @ C


def forward(A, B, X):
    """The whole net: inner edges add, the outer edge maps the sum."""
    inner = edge(A[0, 0], X[:, 0]) + edge(A[0, 1], X[:, 1])
    return edge(B[0, 0], inner)


def affine_r2(f, g):
    """Best-affine-fit R^2 of f against target shape g."""
    M = np.stack([g, np.ones_like(g)], axis=1)
    coef, *_ = np.linalg.lstsq(M, f, rcond=None)
    resid = f - M @ coef
    return 1 - resid.var() / f.var(), coef
