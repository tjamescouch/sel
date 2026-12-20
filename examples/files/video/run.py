"""Next-frame prediction as a codec would use it: video.sel solves Horn and
Schunck's optical-flow energy as a selection, and the checks account for the
bits -- where temporal prediction collapses the rate, and where naively
shipping the motion field gives the whole saving back.

    python examples/files/video/run.py          # ~4 min; writes video.png
"""
import argparse
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
LAM = 0.02


def setup(n=192, F=16):
    return reference.make_clip(n=n, F=F)


def sel_flow(I1, I2, rounds=3):
    """Warp-and-relinearize: each round solves the linearized energy in SEL
    around the current flow, the classic cure for displacements beyond the
    linearization's reach."""
    n = I1.shape[0]
    d = np.zeros((n, n, 2))
    for _ in range(rounds):
        Ix, Iy, It = reference.hs_terms(reference.warp(I1, d), I2)
        w = sel.Program((here / "video.sel").read_text(),
                        data={"Ix": Ix, "Iy": Iy, "It": It, "n": n,
                              "lam": LAM}).run("flow")
        assert w.converged, w.note
        d = d + np.stack([np.asarray(w.values["u"]),
                          np.asarray(w.values["v"])], -1)
    return d


def solve(frames, rounds=3):
    return [sel_flow(frames[t], frames[t + 1], rounds=rounds)
            for t in range(len(frames) - 1)]


def check(frames, masks, pan, qv, flows, t=7):
    I1, I2, d = frames[t], frames[t + 1], flows[t]

    # one linearization of the energy, against CG on the same quadratic
    Ix, Iy, It = reference.hs_terms(I1, I2)
    w = sel.Program((here / "video.sel").read_text(),
                    data={"Ix": Ix, "Iy": Iy, "It": It, "n": I1.shape[0],
                          "lam": LAM}).run("flow")
    d1 = np.stack([np.asarray(w.values["u"]), np.asarray(w.values["v"])], -1)
    gap = np.max(np.abs(d1 - reference.hs_cg(Ix, Iy, It, lam=LAM)))
    print(f"SEL vs CG, same quadratic: {gap:.1e} px")
    assert gap < 1e-3

    # the refined flow against the construction's exact motion
    dgt = reference.gt_flow(masks, pan, qv, t)
    epe = np.linalg.norm(d - dgt, axis=-1)
    bg = ~masks[t + 1]
    print(f"endpoint error: background median {np.median(epe[bg]):.3f} px, "
          f"moving block median {np.median(epe[masks[t + 1]]):.3f} px")
    assert np.median(epe[bg]) < 0.2

    # the prediction ladder
    p0 = reference.psnr(I1, I2)
    p1 = reference.psnr(reference.warp(I1, d), I2)
    pg = reference.psnr(reference.warp(I1, dgt), I2)
    print(f"predict the next frame: previous frame {p0:.2f} dB, "
          f"flow-warped {p1:.2f} dB, exact-motion-warped {pg:.2f} dB")
    assert p1 - p0 > 10            # prediction is worth over 10 dB here
    assert p1 > pg - 0.5           # estimated flow predicts as well as truth

    # the codec accounting, all rates at one quantization step
    intra = reference.entropy(I2)
    r1 = reference.entropy(I2 - reference.warp(I1, d))
    dense_cost = sum(reference.entropy(np.round(d[..., k] * 8), step=1)
                     for k in range(2))
    print(f"rate: intra {intra:.2f} bits/px, flow residual {r1:.2f} "
          f"({r1 / intra * 100:.0f}%), dense flow field {dense_cost:.2f}")
    assert r1 < 0.3 * intra        # prediction collapses the pixel rate...
    assert r1 + dense_cost > intra  # ...and naive dense motion gives it back

    dblk, q = reference.block_motion(d)
    rb = reference.entropy(I2 - reference.warp(I1, dblk))
    mb = sum(reference.entropy(q[..., k], step=1) for k in range(2)) \
        * q[..., 0].size / I2.size
    print(f"block motion (16x16, 1/8 px): residual {rb:.2f} bits/px + "
          f"motion {mb * 1000:.0f} millibits/px -> P-frame = "
          f"{(rb + mb) / intra * 100:.0f}% of an I-frame")
    assert rb + mb < 0.35 * intra
    assert mb < 0.01 * intra

    # the whole clip
    tot_i, tot_p = 0.0, 0.0
    for s in range(len(flows)):
        tot_i += reference.entropy(frames[s + 1])
        dblk, q = reference.block_motion(flows[s])
        tot_p += reference.entropy(frames[s + 1] - reference.warp(frames[s], dblk))
        tot_p += sum(reference.entropy(q[..., k], step=1) for k in range(2)) \
            * q[..., 0].size / frames[s].size
    print(f"clip of {len(frames)} frames: P-frames total "
          f"{tot_p / tot_i * 100:.0f}% of all-intra")
    assert tot_p < 0.4 * tot_i
    return d1, epe


def draw(frames, masks, pan, qv, flows, epe, t=7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    I1, I2, d = frames[t], frames[t + 1], flows[t]
    dgt = reference.gt_flow(masks, pan, qv, t)
    fig, ax = plt.subplots(2, 3, figsize=(11.6, 7.4), dpi=110,
                           layout="constrained")
    fig.suptitle('next-frame prediction:  "flow = @[u, v] mean((Ix u + Iy v '
                 '- It)^2) + lam (mean(dr(u)^2) + ...)"', fontsize=11)
    s = 12
    g = np.arange(8, I1.shape[0] - 8, s)
    Y, X = np.meshgrid(g, g, indexing="ij")
    ax[0, 0].imshow(I2, cmap="gray")
    ax[0, 0].quiver(X, Y, d[Y, X, 1], d[Y, X, 0], color="tab:orange",
                    angles="xy", scale_units="xy", scale=0.12, width=0.004)
    ax[0, 0].set_title(f"frame {t + 1} with the estimated flow\n"
                       "(pan right-down, block moving its own way)", fontsize=9)
    ax[0, 1].imshow(np.abs(I2 - I1), cmap="magma", vmin=0, vmax=0.4)
    ax[0, 1].set_title(f"|change| vs previous frame\n"
                       f"{reference.psnr(I1, I2):.1f} dB", fontsize=9)
    ax[0, 2].imshow(np.abs(I2 - reference.warp(I1, d)), cmap="magma",
                    vmin=0, vmax=0.4)
    ax[0, 2].set_title("|change| vs flow-warped previous frame\n"
                       f"{reference.psnr(reference.warp(I1, d), I2):.1f} dB "
                       "-- what the P-frame must still send", fontsize=9)
    ax[1, 0].imshow(np.linalg.norm(d - dgt, axis=-1), cmap="viridis",
                    vmin=0, vmax=2)
    ax[1, 0].set_title("flow error vs the construction's exact motion\n"
                       "(it concentrates on the motion boundary)", fontsize=9)

    intra = reference.entropy(I2)
    r1 = reference.entropy(I2 - reference.warp(I1, d))
    dense = r1 + sum(reference.entropy(np.round(d[..., k] * 8), step=1)
                     for k in range(2))
    dblk, q = reference.block_motion(d)
    blk = reference.entropy(I2 - reference.warp(I1, dblk)) + \
        sum(reference.entropy(q[..., k], step=1) for k in range(2)) \
        * q[..., 0].size / I2.size
    bars = {"intra\n(no prediction)": intra,
            "zero motion\nresidual": reference.entropy(I2 - I1),
            "flow residual\n+ dense field": dense,
            "flow residual\n+ block motion": blk}
    cs = ["0.45", "tab:blue", "tab:red", "tab:green"]
    ax[1, 1].bar(range(4), bars.values(), color=cs)
    ax[1, 1].axhline(intra, color="0.7", lw=0.8, ls="--")
    ax[1, 1].set_xticks(range(4), bars.keys(), fontsize=7.5)
    ax[1, 1].set_ylabel("bits/px at one quantization step", fontsize=8)
    ax[1, 1].set_title("the accounting: dense motion costs more\n"
                       "than it saves; block motion keeps the win", fontsize=9)

    strip = [frames[s][::4, ::4] for s in (0, 5, 10, 15)]
    ax[1, 2].imshow(np.hstack(strip), cmap="gray")
    ax[1, 2].set_title("the clip: a pan plus one moving block\n"
                       "(frames 0, 5, 10, 15)", fontsize=9)
    for a in ax.flat:
        if a is not ax[1, 1]:
            a.set_xticks([]); a.set_yticks([])
    fig.savefig(here / "video.png")
    print("wrote video.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--no-plot", action="store_true")
    o = a.parse_args()
    frames, masks, pan, qv = setup()
    flows = solve(frames)
    _, epe = check(frames, masks, pan, qv, flows)
    if not o.no_plot:
        draw(frames, masks, pan, qv, flows, epe)
