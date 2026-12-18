"""examples/files/codec: a VAE codec tuned to one image. The tests train a
shorter run (4000 adam steps, ~8 s) and hold the codec to its claims: the
shipped numpy decoder is SEL's forward pass row for row, quantisation and
fp16 cost little, and the VAE beats PCA at the same latent budget -- the
linear codec is the bar the nonlinearity must clear."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("matplotlib")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "codec"
_spec = importlib.util.spec_from_file_location("codec_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

K, HID, BITS = 16, 96, 5


@pytest.fixture(scope="module")
def solved():
    img = reference.load_image()
    Xtr = reference.patches(img, 16)
    Xev = reference.patches(img, 32)
    Xtr_c = Xtr - Xtr.mean(1, keepdims=True)
    eps = np.random.default_rng(0).normal(size=(len(Xtr), K))
    src = (here / "codec.sel").read_text().replace("adam(0.002, 12000)",
                                                   "adam(0.002, 4000)")
    w = sel.Program(src, data={"X": Xtr_c, "Ns": eps, "R": len(Xtr_c),
                               "D": 1024, "Hh": HID, "K": K, "s2": 0.003}).run("elbo")
    wts = {k: np.asarray(v) for k, v in w.values.items()}
    return img, Xtr_c, Xev, wts


def test_shipped_decoder_is_the_sel_forward_pass(solved):
    _, _, Xev, wts = solved
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    sel_rec = np.asarray(sel.Program(
        (here / "decode.sel").read_text(),
        data={"Xe": Xev_c, "Re": len(Xev_c), "D": 1024, "Hh": HID,
              "K2": 2 * K, "K": K,
              **{k.split(".")[1]: v for k, v in wts.items()}}).eval("rec"))
    mu, _ = reference.encode(wts, Xev_c, K)
    assert np.max(np.abs(sel_rec - reference.decode(wts, mu))) < 1e-12


def test_quantisation_and_fp16_cost_little(solved):
    _, _, Xev, wts = solved
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255
    mu, _ = reference.encode(wts, Xev_c, K)
    exact = reference.psnr(reference.decode(wts, mu) + dc, Xev)
    muq = reference.quantize(mu, BITS)
    w16 = {k: v.astype(np.float16).astype(np.float64) for k, v in wts.items()}
    shipped = reference.psnr(reference.decode(w16, muq) + dc, Xev)
    assert exact - shipped < 0.6


def test_vae_beats_pca_at_the_same_budget(solved):
    _, Xtr_c, Xev, wts = solved
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255
    mu, _ = reference.encode(wts, Xev_c, K)
    vae = reference.psnr(reference.decode(wts, reference.quantize(mu, BITS)) + dc, Xev)
    pca = reference.psnr(reference.pca_codec(Xtr_c, Xev_c, dc, K, BITS), Xev)
    assert vae > pca + 0.4          # measured +0.80 at these settings


def test_entropy_coder_bound_is_real(solved):
    # raw-bit accounting shortchanges the codec against JPEG, whose files
    # include a Huffman stage; the quantized symbols are far from uniform,
    # so an ideal entropy coder cuts the latent rate by over a fifth
    _, _, Xev, wts = solved
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    mu, _ = reference.encode(wts, Xev_c, K)
    h = reference.entropy_bits(mu, BITS, np.round(Xev.mean(1) * 255))
    assert h < 0.8 * (K * BITS + 8)


def test_bit_allocation_is_already_done(solved):
    # JPEG needs a quantization matrix because the DCT leaves a variance
    # ladder; the ELBO's KL term whitens the latents during training, so
    # optimal per-dimension allocation has nothing left to win
    _, _, Xev, wts = solved
    Xev_c = Xev - Xev.mean(1, keepdims=True)
    dc = np.round(Xev.mean(1, keepdims=True) * 255) / 255
    mu, _ = reference.encode(wts, Xev_c, K)
    sds = mu.std(0)
    assert float(sds.max() / sds.min()) < 2.0
    equal = reference.psnr(reference.decode(wts, reference.quantize(mu, BITS)) + dc, Xev)
    alloc = reference.hull_bits(mu, lambda Z: reference.decode(wts, Z),
                                Xev - dc, K * BITS)
    best = reference.psnr(reference.decode(wts, reference.quantize_alloc(mu, alloc)) + dc, Xev)
    assert abs(best - equal) < 0.3


def test_posteriors_are_informative(solved):
    # the KL did not collapse the code: posterior widths stay well under the
    # prior's, so the latents carry information
    _, _, Xev, wts = solved
    _, sd = reference.encode(wts, Xev - Xev.mean(1, keepdims=True), K)
    assert float(np.median(sd)) < 0.5
