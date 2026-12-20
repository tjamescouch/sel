"""The minimal-surface hunt: minimise the area of an extracted
isosurface over a family of cubic-symmetric fields, and check the two
minima it finds against published surfaces -- by area and by genus,
both measured with an independent explicit triangulation
(reference.py, sel-free).

    python examples/files/schwarz/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N = 32


def solve():
    p = sel.load(here / "schwarz.sel")
    neovius = p.run("schwarz")                      # the file's start finds Neovius
    print(neovius)
    assert neovius.converged
    schwarz_p = p.run("schwarz", start={"a": np.full(5, 0.01)})
    print(schwarz_p)
    assert schwarz_p.converged
    return np.asarray(schwarz_p["a"]), np.asarray(neovius["a"]), \
        float(schwarz_p.objective), float(neovius.objective)


def check(a_p, a_n, area_p, area_n):
    # triangulate both solved fields with the independent construction
    tp = reference.triangulate(reference.field_on_grid(a_p, N))
    tn = reference.triangulate(reference.field_on_grid(a_n, N))

    # the spline formula and the explicit triangles agree on the area
    ref_p, ref_n = reference.area(tp, N), reference.area(tn, N)
    print(f"Schwarz P: argmin {area_p:.4f}, triangulated {ref_p:.4f}, "
          f"published {reference.P_AREA}")
    print(f"Neovius:   argmin {area_n:.4f}, triangulated {ref_n:.4f}")
    assert abs(area_p - ref_p) < 0.02
    assert abs(area_n - ref_n) < 0.04

    # the first minimum IS Schwarz P: area at the published value (to
    # grid accuracy) and the published genus
    assert abs(area_p - reference.P_AREA) < 0.02
    g_p, g_n = reference.genus(tp, N), reference.genus(tn, N)
    print(f"genus: P {g_p} (published {reference.P_GENUS}), "
          f"Neovius {g_n} (published {reference.NEOVIUS_GENUS})")
    assert g_p == reference.P_GENUS

    # the second minimum has Neovius's genus -- the surfaces are
    # different topological objects, found by the same argmin
    assert g_n == reference.NEOVIUS_GENUS
    return tp, tn


def draw(tp, tn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.style.use("dark_background")

    fig = plt.figure(figsize=(11, 5.4), dpi=160)
    for pos, tris, title in [(1, tp, "Schwarz P -- area 2.345, genus 3"),
                             (2, tn, "Neovius -- area 3.52, genus 9")]:
        ax = fig.add_subplot(1, 2, pos, projection="3d")
        # clip to one unit cell for a clean render
        keep = (tris < N).all(axis=(1, 2)) & (tris >= 0).all(axis=(1, 2))
        height = tris[keep][:, :, 2].mean(axis=1) / N
        pc = Poly3DCollection(tris[keep], alpha=0.95, linewidth=0.15,
                              edgecolor="black", facecolor=plt.cm.cool(height))
        ax.add_collection3d(pc)
        ax.set_xlim(0, N); ax.set_ylim(0, N); ax.set_zlim(0, N)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(title)
    fig.suptitle("Minimise the area of the extracted surface and "
                 "triply periodic minimal surfaces come out")
    fig.tight_layout()
    fig.savefig(here / "schwarz.png")
    print(f"wrote {here / 'schwarz.png'}")


if __name__ == "__main__":
    draw(*check(*solve()))
