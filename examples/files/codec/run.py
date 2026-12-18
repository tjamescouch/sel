"""A one-image codec: train codec.sel's VAE on the 32x32 patches of one
image, then account for every bit it would ship -- quantized latents, DC
terms, and the fp16 decoder weights -- against PCA and JPEG.

    python examples/files/codec/run.py                  # ~40 s; writes codec.png
    python examples/files/codec/run.py --image photo.png
    python examples/files/codec/run.py --no-plot
"""
import argparse
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
K, HID, S2, BITS = 16, 96, 0.003, 5
P = reference.PATCH


def setup(path=None):
    img = reference.load_image(path)
    Xtr = reference.patches(img, P // 2)          # overlapping, for training
    Xev = reference.patches(img, P)               # the tiling the codec sends
    eps = np.random.default_rng(0).normal(size=(len(Xtr), K))
    return img, Xtr - Xtr.mean(1, keepdims=True), Xev, eps


def solve(Xtr_c, eps):
    p = sel.Program((here / "codec.sel").read_text(),
                    data={"X": Xtr_c, "Ns": eps, "R": len(Xtr_c),
                          "D": P * P, "Hh": HID, "K": K, "s2": S2})
    w = p.run("elbo")
    print(f"elbo {float(w.objective):.1f} after training")
    return {k: np.asarray(v) for k, v in w.values.items()}


def codec(wts, Xev, bits=BITS, dtype=np.float16):
    """What the decoder would see: quantized latents, 8-bit DC, dtype weights."""
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    mu, _ = reference.encode(wts, Xev_c, K)
    muq = reference.quantize(mu, bits)
    w16 = {k: v.astype(dtype).astype(np.float64) for k, v in wts.items()}
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255
    return reference.decode(w16, muq) + dc, muq


def check(img, Xtr_c, Xev, wts, default_image=True):
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255

    # the numpy decoder that ships is the SEL forward pass, row for row
    sel_rec = np.asarray(sel.Program(
        (here / "decode.sel").read_text(),
        data={"Xe": Xev_c, "Re": len(Xev_c), "D": P * P, "Hh": HID,
              "K2": 2 * K, "K": K,
              **{k.split(".")[1]: v for k, v in wts.items()}}).eval("rec"))
    mu, _ = reference.encode(wts, Xev_c, K)
    gap = np.max(np.abs(sel_rec - reference.decode(wts, mu)))
    print(f"SEL vs numpy decode      {gap:.1e}")
    assert gap < 1e-12

    full = reference.psnr(reference.decode(wts, mu) + dc, Xev)
    nparams = sum(v.size for k, v in wts.items() if k.startswith("dec"))
    weight_bits = nparams * 16                    # only the decoder ships

    # the bit depth is a measured choice, not a constant: the image's
    # operating point decides how fine the latents must be quantized --
    # take the smallest depth that costs under half a dB
    bq, vae = None, None
    for b in (4, 5, 6, 7):
        rec, _ = codec(wts, Xev, bits=b)
        p = reference.psnr(rec, Xev)
        lat = len(Xev) * (K * b + 8) + 2 * K * 16
        print(f"  {b} bits/latent: {p:.2f} dB at "
              f"{(weight_bits + lat) / img.size:.3f} bpp all-in")
        if bq is None and full - p < 0.5:
            bq, vae = b, p
    assert bq is not None, "even 7 bits lost half a dB"
    print(f"PSNR: exact {full:.2f} dB -> quantized+fp16 {vae:.2f} dB at {bq} bits")
    rec64, _ = codec(wts, Xev, bits=bq, dtype=np.float64)
    assert reference.psnr(rec64, Xev) - vae < 0.05  # fp16 weights cost ~nothing

    B = reference.pca_basis(Xtr_c, K)
    pca = reference.psnr(reference.pca_codec(Xtr_c, Xev_c, dc, K, bq, B=B), Xev)
    print(f"PCA, same latents and bits: {pca:.2f} dB  (VAE is {vae - pca:+.2f} dB)"
          + ("" if vae > pca else " -- the linear codec wins on this image"))
    if default_image:
        assert vae > pca + 0.5    # measured on the bundled portrait; on smooth
    #   photographic content the sign can flip (see the README) -- for your
    #   own --image the comparison is reported, not presumed

    # every bit the codec would ship, against JPEG with the same budget
    latent_bits = len(Xev) * (K * bq + 8) + 2 * K * 16   # + the range floats
    total = weight_bits + latent_bits
    bpp = total / img.size
    print(f"shipped: {nparams} decoder weights at fp16 = {weight_bits / 1e6:.2f} Mbit, "
          f"latents+DC = {latent_bits / 1e3:.0f} kbit -> {bpp:.2f} bpp all-in")
    j = reference.jpeg_at(img, total)
    if j is not None:
        q, jb, jimg = j
        print(f"JPEG in the same {total / 1e3:.0f} kbit (q{q}): "
              f"{reference.psnr(jimg, img):.2f} dB -- "
              + ("JPEG wins outright at this size" if reference.psnr(jimg, img) > vae
                 else "the codec wins"))
    at4k = (weight_bits + 8100 * (K * bq + 8)) / (3840 * 2160)
    print(f"the same decoder amortised over a 4K image's ~8100 patches: {at4k:.3f} bpp")

    # the two refinements every real codec has, measured here so we know
    # what each is worth (the README says why neither answer is obvious)
    h = reference.entropy_bits(mu, bq, np.round(Xev.mean(1) * 255))
    raw = K * bq + 8
    ent_bpp = (weight_bits + len(Xev) * h + 2 * K * 16) / img.size
    print(f"an ideal entropy coder: {h:.1f} bits/patch vs {raw} raw "
          f"({(h / raw - 1) * 100:.0f}%) -> {ent_bpp:.3f} bpp all-in")
    assert h < 0.85 * raw                 # the symbols are far from uniform

    w16 = {k: v.astype(np.float16).astype(np.float64) for k, v in wts.items()}
    alloc = reference.hull_bits(mu, lambda Z: reference.decode(w16, Z),
                                Xev - dc, K * bq)
    rec_a = reference.decode(w16, reference.quantize_alloc(mu, alloc)) + dc
    gain = reference.psnr(rec_a, Xev) - vae
    sds = mu.std(0)
    print(f"optimal bit allocation, same budget: {gain:+.2f} dB "
          f"(alloc {alloc.min()}..{alloc.max()} bits; latent stds "
          f"{sds.min():.2f}..{sds.max():.2f} -- the KL already whitened them)")
    assert abs(gain) < 0.3                # nothing left for allocation to win
    assert sds.max() / sds.min() < 2.0    # because the latents are whitened

    # the same bound for the linear codec, whose shipped basis is 6x smaller
    # than the decoder: its all-in rate lands where JPEG degrades hardest
    hp = reference.entropy_bits(Xev_c @ B.T, bq, np.round(Xev.mean(1) * 255))
    pca_total = B.size * 16 + len(Xev) * hp + 2 * K * 16
    jp = reference.jpeg_at(img, int(pca_total))
    line = (f"entropy-coded PCA all-in: {pca_total / img.size:.3f} bpp at "
            f"{pca:.2f} dB; JPEG there: ")
    if jp is None:
        print(line + "no JPEG fits -- the linear codec wins that rate")
    else:
        jpsnr = reference.psnr(jp[2], img)
        print(line + f"{jpsnr:.2f} dB (q{jp[0]}) -- "
              + ("JPEG still wins" if jpsnr > pca else
                 "the one-image linear codec beats JPEG at this rate"))
    return vae, pca, bq


def draw(img, Xev, wts, Xtr_c, vae, pca, bq=BITS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H, W = img.shape
    rows, cols = H // P, W // P

    def tile(X):
        return X.reshape(rows, cols, P, P).transpose(0, 2, 1, 3).reshape(rows * P, cols * P)

    crop = np.s_[96:224, 112:288]
    rec, _ = codec(wts, Xev, bits=bq)
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255
    prec = reference.pca_codec(Xtr_c, Xev_c, dc, K, bq)
    shown = {f"the image ({W}x{H}, grayscale)": tile(Xev),
             f"VAE codec: {K} latents x {bq} bits a patch\nPSNR {vae:.2f} dB": tile(rec),
             f"PCA, same budget\nPSNR {pca:.2f} dB": tile(prec)}
    fig, ax = plt.subplots(2, 3, figsize=(10.8, 7.6), dpi=110, layout="constrained",
                           height_ratios=[2.2, 1])
    fig.suptitle('a codec tuned to one image:  "elbo = @ E[(x, e) ~ Dtr] '
                 '(||g(z) - x||^2 / (2 s2) + KL(...))"', fontsize=11)
    for j, (t, im) in enumerate(shown.items()):
        ax[0, j].imshow(im, cmap="gray", vmin=0, vmax=1)
        ax[0, j].set_title(t, fontsize=10)
        ax[1, j].imshow(im[crop], cmap="gray", vmin=0, vmax=1)
    ax[1, 0].set_ylabel("detail", fontsize=9)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(here / "codec.png")
    print("wrote codec.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--image", default=None)
    a.add_argument("--no-plot", action="store_true")
    o = a.parse_args()
    img, Xtr_c, Xev, eps = setup(o.image)
    wts = solve(Xtr_c, eps)
    vae, pca, bq = check(img, Xtr_c, Xev, wts, default_image=o.image is None)
    if not o.no_plot:
        draw(img, Xev, wts, Xtr_c, vae, pca, bq)
