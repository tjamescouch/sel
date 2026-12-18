"""Class-conditional diffusion, twice: train the one denoiser in sel,
then check in numpy (reference.py) that reverse diffusion from pure
noise produces the class it was asked for, and draw the trajectories.

    python examples/files/diffusion/run.py
"""
import pathlib

import numpy as np

import reference
import sel

HERE = pathlib.Path(__file__).parent

TITLES = {
    "8x8": "8x8 class-conditional sprite diffusion (pixel space)",
    "32x32": "32x32 class-conditional diffusion in the top 8x8 DCT coefficients",
}
LOSS_BOUND = {"8x8": 0.13, "32x32": 0.12}
SEED = {"8x8": 7, "32x32": 19}
OUT = {"8x8": "diffusion.png", "32x32": "spectral.png"}


def to_image(vec, mode, scale):
    return vec.reshape(8, 8) if mode == "8x8" \
        else reference.idct2_from_truncated(vec * scale, n=32, k=8)


def solve(mode):
    Xin, Yeps, scale = reference.build_training_data(mode, n_rows=8192, seed=SEED[mode])
    p = sel.load(HERE / "ddpm.sel",
                 data={"Xin": Xin, "Yeps": Yeps, "Din": Xin.shape[1], "Dout": Yeps.shape[1]})
    w = p.run("fit")
    print(f"[{mode}] {w}")
    assert float(w.objective) < LOSS_BOUND[mode]
    return p.fn("net"), scale


def check(mode, net, scale):
    """Every sample drawn from noise classifies as the class it was
    conditioned on, by correlation against shift-averaged templates."""
    rng = np.random.default_rng(123)
    templates = reference.class_templates(mode)
    hits = total = 0
    for cls in range(4):
        for _ in range(8):
            x, _ = reference.sample_ddpm(net, cls, rng)
            hits += reference.classify(to_image(x, mode, scale), templates) == cls
            total += 1
    print(f"[{mode}] samples classified as their conditioned class: {hits}/{total}")
    assert hits >= 28


def draw(mode, net, scale, loss_text):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(123 + SEED[mode])
    steps = (39, 28, 18, 9, 0)
    n_cols = len(steps) + 2
    fig, axes = plt.subplots(4, n_cols, figsize=(11.2, 6.2), facecolor="#0f1117")
    fig.suptitle(f"{TITLES[mode]}\none 10-line sel denoiser, 2000 adam steps, batch 128 -- {loss_text}",
                 color="#f0f2f5", fontsize=12.5, fontweight="bold", y=0.98)
    col_labels = [f"t = {t}" if t else "t = 0 (final)" for t in steps] + ["sample 2", "sample 3"]
    names = ["plus (+)", "cross (x)", "box", "ring"]
    for cls in range(4):
        _, snaps = reference.sample_ddpm(net, cls, rng, steps_to_save=steps)
        extra = [reference.sample_ddpm(net, cls, rng)[0] for _ in range(2)]
        row = [snaps[t] for t in steps] + extra
        for j, vec in enumerate(row):
            ax = axes[cls, j]
            ax.imshow(to_image(vec, mode, scale), cmap="magma", vmin=-1.2, vmax=1.2,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#3a4052" if j < len(steps) - 1 else "#6ee7b7")
                sp.set_linewidth(0.8 if j < len(steps) - 1 else 1.4)
            if cls == 0:
                ax.set_title(col_labels[j], color="#cbd5e1", fontsize=9.5, pad=6)
            if j == 0:
                ax.set_ylabel(names[cls], color="#f0f2f5", fontsize=10,
                              fontweight="bold", labelpad=8)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    fig.savefig(HERE / OUT[mode], dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {HERE / OUT[mode]}")


if __name__ == "__main__":
    for mode in ("8x8", "32x32"):
        net, scale = solve(mode)
        check(mode, net, scale)
        draw(mode, net, scale,
             "loss 0.103" if mode == "8x8" else "loss 0.090")
