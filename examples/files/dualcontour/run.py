"""Dual contouring as one argmin: solve, check the vertices against the
field itself (reference.py, sel-free), and draw the point cloud.

    python examples/files/dualcontour/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    p = sel.load(here / "dualcontour.sel")
    w = p.run("surface")
    print(w)
    assert w.converged
    return np.asarray(w["v"])


def check(v):
    hit = reference.cells_with_crossings()
    print(f"{hit.sum()} of {hit.size} cells carry surface")
    assert 400 < hit.sum() < 2500

    # every chosen vertex sits on the surface: |f| there is a small
    # fraction of a cell, whether or not the vertex stayed home
    X, Y, Z = reference.vertex_positions(v)
    resid = np.abs(reference.field(X, Y, Z))[hit]
    print(f"|f| at vertices: median {np.median(resid):.4f}, "
          f"max {resid.max():.4f} (cell size {reference.H:.3f})")
    assert resid.max() < 0.3 * reference.H

    # most stay inside their own cell; along the cube's edges the two
    # face planes are the only constraints, the normal equations go
    # degenerate along the edge direction, and the vertex slides -- the
    # classic dual-contouring failure mode, visible here, not hidden
    # a cell spans -0.5..0.5 of itself in these units (F44: an earlier
    # bound of 1.0 quietly allowed half a cell of slide)
    m = np.abs(v).max(axis=-1)[hit]
    inside = (m <= 0.5).sum() / hit.sum()
    print(f"{inside:.0%} of vertices stay within their cell "
          f"({(m > 0.5).sum()} slide along the cube's edge degeneracy)")
    assert inside > 0.65
    return hit, np.abs(v).max(axis=-1) <= 0.5, X, Y, Z


def draw(hit, home, X, Y, Z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    keep = hit & home
    fig = plt.figure(figsize=(7.2, 6.0), dpi=160)
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[keep], Y[keep], Z[keep], s=6, c=Z[keep], cmap="cool")
    ax.set_title("Dual contouring as an argmin: cube minus ball,\n"
                 "one vertex per cell, no lookup table")
    ax.set_box_aspect((1, 1, 1), zoom=1.2)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(here / "dualcontour.png")
    print(f"wrote {here / 'dualcontour.png'}")


if __name__ == "__main__":
    v = solve()
    draw(*check(v))
