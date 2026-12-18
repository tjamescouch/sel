"""Solve the five variational image denoisers in denoise.sel, check each
against its independent reference (2D DCT-II closed forms for Tikhonov and
Laplacian; pure-NumPy/SciPy L-BFGS-B for TV, Huber-TV, and L1-TV), and draw
the comparison picture (denoise.png).

    python examples/files/denoise/run.py              # writes denoise.png
    python examples/files/denoise/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
METHODS = ("tikhonov", "laplacian", "tv", "huber_tv", "l1_tv")


def solve():
    t0 = time.time()
    # the program prepares its own data now; the references read the SAME
    # image and operators back out of it, so both sides see one phantom
    prog = sel.Program((here / "denoise.sel").read_text())
    clean = np.asarray(prog.eval("clean"))
    noisy = np.asarray(prog.eval("y"))
    imp_mask = np.asarray(prog.eval("imp")) > 0.5
    data = dict(reference.PARAMS, N=48,
                D=np.asarray(prog.eval("D")), DT=np.asarray(prog.eval("DT")),
                L=np.asarray(prog.eval("L")), y=noisy)
    for k, v in reference.PARAMS.items():   # one source of truth
        if k != "N":
            assert float(prog.eval(k)) == v, k
    sols, witnesses = {}, {}
    for name in METHODS:
        w = prog.run(name)
        witnesses[name] = w
        sols[name] = np.asarray(w["u"])
        rmse = float(np.sqrt(np.mean((sols[name] - clean) ** 2)))
        print(f"{name:<10} converged={w.converged}  obj={w.objective:8.3f}  rmse={rmse:.4f}")
    print(f"[{time.time() - t0:.2f} s for all five]")
    return clean, noisy, imp_mask, data, sols, witnesses


def check(clean, noisy, imp_mask, data, sols, witnesses):
    for name, w in witnesses.items():
        assert w.converged, f"{name} did not converge"

    # 1 & 2: Exact 2D DCT-II spectral closed forms
    tik_ref = reference.tikhonov_exact(noisy, data["lam_h1"])
    lap_ref = reference.laplacian_exact(noisy, data["lam_h2"])
    d_tik = float(np.max(np.abs(sols["tikhonov"] - tik_ref)))
    d_lap = float(np.max(np.abs(sols["laplacian"] - lap_ref)))
    assert d_tik < 1e-6, d_tik
    assert d_lap < 1e-6, d_lap

    # 3, 4, 5: Independent pure-NumPy/SciPy L-BFGS-B
    gaps = {}
    for name in ("tv", "huber_tv", "l1_tv"):
        u_ref, fun_ref = reference.scipy_denoise(
            name, noisy, data["D"], data["DT"],
            eps=data["eps"], delta=data["delta"],
            lam_tv=data["lam_tv"], lam_l1=data["lam_l1"],
        )
        obj_gap = abs(witnesses[name].objective - fun_ref)
        img_diff = float(np.max(np.abs(sols[name] - u_ref)))
        assert obj_gap < 1e-4, (name, obj_gap)
        assert img_diff < 5e-3, (name, img_diff)
        gaps[name] = (obj_gap, img_diff)

    # Qualitative structural signatures
    # L1-TV resists impulse outliers far better than L2-TV
    imp_err_tv = float(np.mean(np.abs(sols["tv"][imp_mask] - clean[imp_mask])))
    imp_err_l1 = float(np.mean(np.abs(sols["l1_tv"][imp_mask] - clean[imp_mask])))
    assert imp_err_l1 < 0.5 * imp_err_tv, (imp_err_l1, imp_err_tv)

    print(
        f"tikhonov vs DCT {d_tik:.1e}; laplacian vs DCT {d_lap:.1e}; "
        + "; ".join(f"{k} obj gap {v[0]:.1e}" for k, v in gaps.items())
        + f"; impulse MAE: TV {imp_err_tv:.3f} vs L1-TV {imp_err_l1:.3f}"
    )


def draw(clean, noisy, sols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.6), dpi=160)

    panels = [
        (axes[0, 0], clean, "Clean phantom\n(ramp, step plateau, disk)"),
        (axes[0, 1], noisy, "Noisy + 2.5% impulses\n(input y)"),
        (axes[0, 2], sols["tikhonov"], "1. Tikhonov (H1)\nblurs sharp edges"),
        (axes[0, 3], sols["laplacian"], "2. Laplacian (H2)\nrings at step edges"),
        (axes[1, 0], sols["tv"], "3. Total Variation (ROF)\nsharp edges, ramp staircases"),
        (axes[1, 1], sols["huber_tv"], "4. Huber-TV\nsharp edges + smooth ramp"),
        (axes[1, 2], sols["l1_tv"], "5. Robust L1-TV\nimmune to impulse spikes"),
    ]

    for ax, img, title in panels:
        rmse = float(np.sqrt(np.mean((img - clean) ** 2)))
        im = ax.imshow(img, cmap="viridis", vmin=-0.05, vmax=1.05, origin="upper")
        if img is not clean:
            title = f"{title}  (RMSE {rmse:.3f})"
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks([])
        ax.set_yticks([])

    # Highlight the 1D slice row on the clean phantom
    row_step = 13
    axes[0, 0].axhline(row_step, color="#ff6b6b", lw=1.2, ls="--")

    # Panel 8: 1D cross-section across the ramp + step plateau
    ax = axes[1, 3]
    xs = np.arange(clean.shape[1])
    ax.plot(xs, clean[row_step], color="0.15", lw=2.2, label="clean")
    ax.plot(xs, sols["tikhonov"][row_step], color="#457b9d", lw=1.4, label="Tikhonov")
    ax.plot(xs, sols["laplacian"][row_step], color="#e9c46a", lw=1.4, label="Laplacian")
    ax.plot(xs, sols["tv"][row_step], color="#2a9d8f", lw=1.4, label="TV")
    ax.plot(xs, sols["l1_tv"][row_step], color="#e76f51", lw=1.6, label="L1-TV")
    ax.set_title(f"Row {row_step} profile (ramp -> step)\nedge blur vs ringing vs crisp step", fontsize=9.5)
    ax.set_xlabel("column index", fontsize=8.5)
    ax.set_ylim(-0.12, 1.05)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "The denoising family: five variational regularisers in SEL, one line apart",
        fontsize=12, y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = here / "denoise.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    clean, noisy, imp_mask, data, sols, witnesses = solve()
    check(clean, noisy, imp_mask, data, sols, witnesses)
    if "--no-plot" not in sys.argv:
        draw(clean, noisy, sols)
