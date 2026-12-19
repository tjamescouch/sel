"""The teapot without sel: the same solids in numpy, welded by hand, and a
brute-force tracer that takes thousands of small even steps along a ray and
bisects the first sign change. It never trusts the distance, only its sign."""
import numpy as np

FLOOR = -0.61
EYE = np.array([0.15, 0.85, 4.15])


def rays(width, height, shift=(0.0, 0.0)):
    """One unit direction per pixel, row by row; shift is in pixels."""
    ahead = np.array([0.12, 0.10, 0.0]) - EYE
    ahead /= np.linalg.norm(ahead)
    right = np.cross(ahead, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, ahead)
    step = 2.0 / (height - 1)
    u = (np.arange(width) - (width - 1) / 2 + shift[0]) * step
    v = ((height - 1) / 2 - np.arange(height) + shift[1]) * step
    u, v = np.meshgrid(u, v)
    d = u[..., None] * right + v[..., None] * up + 2.35 * ahead
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)


def weld(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)       # the mix form of the same soft minimum
    return b + (a - b) * h - k * h * (1 - h)


def carve(a, b, k):
    return -weld(-a, -b, k)


def ball(p, centre, r):
    return np.linalg.norm(p - centre, axis=-1) - r


def egg(p, centre, radii):
    q, radii = p - np.array(centre), np.array(radii)
    k0 = np.linalg.norm(q / radii, axis=-1)
    return k0 * (k0 - 1) / np.maximum(np.linalg.norm(q / radii ** 2, axis=-1), 1e-6)


def ring(p, centre, axis, big, small):
    q = p - np.array(centre)
    flat = np.linalg.norm(np.delete(q, axis, axis=-1), axis=-1)
    return np.hypot(flat - big, q[..., axis]) - small


def rod(p, a, b, ra, rb):
    a, b = np.array(a), np.array(b)
    h = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def pot(p):
    s, c = 0.37460659, 0.92718385                    # sin and cos of 22 degrees
    p = p @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    y = p[..., 1]
    body = carve(egg(p, (0, 0, 0), (0.88, 0.62, 0.88)), -(y + 0.56), 0.04)
    body = weld(body, ring(p, (0, -0.55, 0), 1, 0.50, 0.06), 0.03)
    body = weld(body, ring(p, (0, 0.52, 0), 1, 0.52, 0.045), 0.03)
    lid = carve(egg(p, (0, 0.44, 0), (0.58, 0.28, 0.58)), -(y - 0.50), 0.02)
    knob = weld(rod(p, (0, 0.68, 0), (0, 0.82, 0), 0.065, 0.065), ball(p, (0, 0.88, 0), 0.13), 0.025)
    body = weld(weld(body, lid, 0.02), knob, 0.025)
    spout = weld(rod(p, (0.68, -0.18, 0), (1.08, -0.02, 0), 0.17, 0.12),
                 rod(p, (1.08, -0.02, 0), (1.38, 0.44, 0), 0.12, 0.085), 0.06)
    spout = weld(spout, ball(p, (1.41, 0.47, 0), 0.088), 0.03)
    handle = carve(ring(p, (-0.78, 0.04, 0), 2, 0.42, 0.075), p[..., 0] + 0.42, 0.02)
    return weld(weld(body, spout, 0.08), handle, 0.03)


def scene(p):
    return np.minimum(pot(p), p[..., 1] - FLOOR)


def first_hit(d, far=14.0, steps=7000):
    """Distance along each ray to the first surface; inf where there is none."""
    out = np.full(len(d), np.inf)
    grid = np.linspace(0.05, far, steps + 1)
    for i, r in enumerate(d):
        inside = scene(EYE + grid[:, None] * r) < 0
        if inside.any():
            j = int(inside.argmax())
            lo, hi = grid[j - 1], grid[j]
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if scene(EYE + mid * r) < 0 else (mid, hi)
            out[i] = hi
    return out


def normals(p, h=1e-5):
    g = np.stack([(scene(p + h * e) - scene(p - h * e)) / (2 * h) for e in np.eye(3)], axis=-1)
    return g / np.linalg.norm(g, axis=-1, keepdims=True)
