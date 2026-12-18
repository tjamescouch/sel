"""sel-free checks for the minimal-surface hunt: triangulate {F = 0} by
explicit marching tetrahedra (actual triangles, welded into a mesh — a
different construction from the closed-form spline the argmin uses),
then measure area and Euler characteristic. Periodic in all three axes.

Single-sources the published constants the checks compare against."""
import itertools

import numpy as np

# Schwarz P: area of the unit-cell surface, and its genus in the 3-torus
P_AREA = 2.345103
P_GENUS = 3
# Neovius: genus 9; area per unit cell ~3.51 (less standardly tabulated,
# so the area check for Neovius is two-method agreement, not a constant)
NEOVIUS_GENUS = 9


def field_on_grid(a, n):
    """FP(a) of schwarz.sel, in numpy: cubic-symmetric cosine modes."""
    x = 2 * np.pi * (np.arange(n) + 0.37) / n
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")

    def sym(h, k, l):
        c = np.cos
        return (c(h*X)*c(k*Y)*c(l*Z) + c(k*X)*c(l*Y)*c(h*Z) + c(l*X)*c(h*Y)*c(k*Z)
                + c(h*X)*c(l*Y)*c(k*Z) + c(k*X)*c(h*Y)*c(l*Z) + c(l*X)*c(k*Y)*c(h*Z)) / 2

    return (sym(1, 0, 0) + a[0]*sym(1, 1, 1) + a[1]*sym(2, 1, 0)
            + a[2]*sym(3, 0, 0) + a[3]*sym(2, 2, 1) + a[4]*sym(3, 1, 1))


def _tet_triangles(P, f):
    """Triangles of {f = 0} in tetrahedra. P: (M, 4, 3) corners, f: (M, 4).
    Returns (T, 3, 3) triangle corner coordinates."""
    def cross_pt(i, j, rows):
        fi, fj = f[rows, i], f[rows, j]
        t = (fi / (fi - fj))[:, None]
        return P[rows, i] * (1 - t) + P[rows, j] * t

    pos = f > 0
    count = pos.sum(axis=1)
    tris = []
    # one corner on its own side (positive alone, or negative alone)
    for alone, others in [(True, False), (False, True)]:
        for c in range(4):
            rows = np.nonzero((count == (1 if alone else 3)) & (pos[:, c] == alone))[0]
            if len(rows) == 0:
                continue
            o = [d for d in range(4) if d != c]
            p0, p1, p2 = (cross_pt(c, d, rows) for d in o)
            tris.append(np.stack([p0, p1, p2], axis=1))
    # two against two: a quad, split along one diagonal
    for a, b in itertools.combinations(range(4), 2):
        cd = [d for d in range(4) if d not in (a, b)]
        c, d = cd
        rows = np.nonzero((count == 2) & pos[:, a] & pos[:, b])[0]
        if len(rows) == 0:
            continue
        pac, pad = cross_pt(a, c, rows), cross_pt(a, d, rows)
        pbc, pbd = cross_pt(b, c, rows), cross_pt(b, d, rows)
        tris.append(np.stack([pac, pad, pbd], axis=1))
        tris.append(np.stack([pac, pbd, pbc], axis=1))
    if not tris:
        return np.zeros((0, 3, 3))
    return np.concatenate(tris, axis=0)


def triangulate(F):
    """Explicit marching tetrahedra on the periodic grid: each cube splits
    into 6 tetrahedra 000 -> one step per axis in an order; returns the
    triangle soup (T, 3, 3) in grid units."""
    n = F.shape[0]
    idx = np.arange(n)
    I, J, K = np.meshgrid(idx, idx, idx, indexing="ij")
    base = np.stack([I, J, K], axis=-1).reshape(-1, 3)

    def corner(off):
        return F[(I + off[0]) % n, (J + off[1]) % n, (K + off[2]) % n].reshape(-1)

    all_tris = []
    for perm in itertools.permutations(range(3)):
        offs = [np.zeros(3, dtype=int)]
        for ax in perm:
            step = offs[-1].copy()
            step[ax] += 1
            offs.append(step)
        P = np.stack([base + o for o in offs], axis=1).astype(float)
        f = np.stack([corner(o) for o in offs], axis=1)
        all_tris.append(_tet_triangles(P, f))
    return np.concatenate(all_tris, axis=0)


def area(tris, n):
    """Total triangle area, normalised to the unit cell."""
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=-1).sum() / n**2


def genus(tris, n):
    """Weld the soup (periodically), split into connected components,
    discard specks (area < 1e-3 of a unit cell), and read the main
    component's genus from V - E + F. Crossing points on shared
    tetrahedron edges are computed from the same two corner values, so
    welding by rounding is exact in practice. If the welded component
    is not a closed manifold this raises rather than report a wrong
    genus: every edge must carry exactly two triangles, and every
    vertex's link must be a single ring (F45: a chain of surfaces
    joined at single vertices has an even chi and slipped through the
    old parity-only check)."""
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csg

    flat = np.round(np.mod(tris.reshape(-1, 3), n), 6)
    verts, inv = np.unique(flat, axis=0, return_inverse=True)
    T = inv.reshape(-1, 3)
    good = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
    T, soup = T[good], tris[good]
    tri_area = 0.5 * np.linalg.norm(
        np.cross(soup[:, 1] - soup[:, 0], soup[:, 2] - soup[:, 0]), axis=-1)
    V = len(verts)
    adj = sp.coo_matrix(
        (np.ones(len(T) * 3),
         (np.concatenate([T[:, 0], T[:, 1], T[:, 2]]),
          np.concatenate([T[:, 1], T[:, 2], T[:, 0]]))), shape=(V, V))
    ncomp, label = csg.connected_components(adj, directed=False)
    best, best_area = None, 0.0
    for c in range(ncomp):
        vmask = label == c
        tmask = vmask[T[:, 0]]
        area_c = tri_area[tmask].sum() / n**2
        if area_c < 1e-3 or area_c <= best_area:
            continue
        Tc = T[tmask]
        e = np.sort(np.concatenate([Tc[:, [0, 1]], Tc[:, [1, 2]], Tc[:, [0, 2]]]), axis=1)
        eu, ecount = np.unique(e, axis=0, return_counts=True)
        if (ecount != 2).any():
            raise ValueError(
                f"non-manifold mesh: {int((ecount != 2).sum())} edges do not "
                "carry exactly two triangles")
        # every vertex's link must be one ring: the opposite edges of its
        # incident triangles, as a graph, form a single connected cycle
        link = {}
        for a, b, c2 in Tc:
            link.setdefault(a, []).append((b, c2))
            link.setdefault(b, []).append((a, c2))
            link.setdefault(c2, []).append((a, b))
        for v0, pairs in link.items():
            parent = {}
            def find(z):
                while parent.setdefault(z, z) != z:
                    parent[z] = parent[parent[z]]
                    z = parent[z]
                return z
            for a, b in pairs:
                parent[find(a)] = find(b)
            if len({find(z) for z in parent}) != 1:
                raise ValueError(
                    f"non-manifold mesh: a vertex's link is not a single ring")
        chi = int(vmask.sum()) - len(eu) + len(Tc)
        if chi % 2:
            raise ValueError(f"non-manifold mesh: component chi = {chi}")
        best, best_area = (2 - chi) // 2, area_c
    return best
