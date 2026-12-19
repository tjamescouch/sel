"""The pictures, made without sel: the same ball, light and sky in numpy.
With edge="soft" the outline is blurred as the program blurs it; with
edge="hard" a ray hits the ball or it does not, as in a real scene."""
import numpy as np

EYE = np.array([0.0, 0.0, -3.0])
LIGHT = np.array([-0.55, 0.72, -0.42]) / np.linalg.norm([-0.55, 0.72, -0.42])
TRUE = {"cx": 0.38, "cy": 0.22, "cz": 0.15, "r": 0.68, "cr": 0.95, "cg": 0.42, "cb": 0.18}


def rays(n):
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(1, -1, n))
    d = np.stack([u, v, np.full_like(u, 1.8)], axis=-1).reshape(-1, 3)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def picture(scene, d, edge="soft"):
    """(pixels, 3) for a scene given as the seven numbers."""
    centre = np.array([scene["cx"], scene["cy"], scene["cz"]])
    colour = np.array([scene["cr"], scene["cg"], scene["cb"]])
    if edge == "hard":
        def positive(a): return np.maximum(a, 0)
        def inside(a): return (a > 0) * 1.0
    else:
        def positive(a): return (a + np.sqrt(a * a + 0.001)) / 2
        def inside(a): return 1 / (1 + np.exp(-14 * a))
    near = d @ (centre - EYE)                                  # along the ray, nearest the centre
    room = near ** 2 - (centre - EYE) @ (centre - EYE) + scene["r"] ** 2
    n = (EYE + (near - np.sqrt(positive(room)))[:, None] * d - centre) / scene["r"]
    half = LIGHT - d
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    lit = colour * (0.14 + 0.86 * positive(n @ LIGHT))[:, None]
    lit += 0.62 * positive((n * half).sum(axis=1))[:, None] ** 24
    sky = np.array([0.04, 0.05, 0.13]) + np.array([0.05, 0.07, 0.16]) * (0.5 + 0.5 * d[:, 1:2])
    on = inside(room)[:, None]
    return on * lit + (1 - on) * sky


def farther(scene, k):
    """The same ball k times as far from the camera and k times as big."""
    c = EYE + k * (np.array([scene["cx"], scene["cy"], scene["cz"]]) - EYE)
    return {**scene, "cx": c[0], "cy": c[1], "cz": c[2], "r": k * scene["r"]}


def seen(scene):
    """What a picture can show: the direction to the ball, its radius over
    its distance, its colour. And the distance itself."""
    to = np.array([scene["cx"], scene["cy"], scene["cz"]]) - EYE
    far = np.linalg.norm(to)
    return to / far, scene["r"] / far, np.array([scene["cr"], scene["cg"], scene["cb"]]), far
