"""sel-free checks for dual contouring: the field, where the surface
crosses each cell's edges, and whether the chosen vertices actually sit
on the surface. Single-sources every constant the checks use."""
import numpy as np

N, L = 22, 1.13
H = 2 * L / N


def field(x, y, z):
    """Cube minus ball -- the same f as dualcontour.sel."""
    cube = np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z)) - 0.8
    ball = 0.95 - np.sqrt(x**2 + y**2 + z**2 + 1e-12)
    return np.maximum(cube, ball)


def cells_with_crossings():
    """Boolean (N, N, N): does any of the cell's 12 edges change sign?"""
    ax = L * (2 * np.arange(N + 1) / N - 1)
    F = field(*np.meshgrid(ax, ax, ax, indexing="ij"))
    hit = np.zeros((N, N, N), dtype=bool)
    S = [(0,0,0),(0,1,0),(0,0,1),(0,1,1),(0,0,0),(1,0,0),(0,0,1),(1,0,1),(0,0,0),(1,0,0),(0,1,0),(1,1,0)]
    E = [(1,0,0)]*4 + [(0,1,0)]*4 + [(0,0,1)]*4
    for (si, sj, sk), (ei, ej, ek) in zip(S, E):
        a = F[si:N+si, sj:N+sj, sk:N+sk]
        b = F[si+ei:N+si+ei, sj+ej:N+sj+ej, sk+ek:N+sk+ek]
        hit |= a * b < 0
    return hit


def vertex_positions(v):
    """World coordinates of each cell's chosen vertex (cell units in v)."""
    lo = L * (2 * np.arange(N) / N - 1)
    centre = lo + H / 2
    X = centre[:, None, None] + H * v[..., 0]
    Y = centre[None, :, None] + H * v[..., 1]
    Z = centre[None, None, :] + H * v[..., 2]
    return X, Y, Z
