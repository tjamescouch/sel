"""examples/files/video: Horn-Schunck flow as a selection, and the P-frame
accounting. The tests run a smaller clip (96x96, 6 frames, 2 refinement
rounds) and hold the example to its claims: SEL matches an independent CG
solution of the same quadratic, the refined flow recovers the known true
motion, prediction beats the previous-frame baseline by a wide margin, and
block motion keeps the rate win that dense motion gives back."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("matplotlib")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "video"
for name, mod in (("video_reference", "reference.py"),):
    _spec = importlib.util.spec_from_file_location(name, here / mod)
    reference = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(reference)

import sel  # noqa: E402

LAM = 0.02


def sel_flow_once(I1, I2):
    Ix, Iy, It = reference.hs_terms(I1, I2)
    w = sel.Program((here / "video.sel").read_text(),
                    data={"Ix": Ix, "Iy": Iy, "It": It, "n": I1.shape[0],
                          "lam": LAM}).run("flow")
    assert w.converged, w.note
    return np.stack([np.asarray(w.values["u"]), np.asarray(w.values["v"])], -1)


@pytest.fixture(scope="module")
def clip():
    frames, masks, pan, qv = reference.make_clip(n=96, F=6, blk=32)
    d = np.zeros((96, 96, 2))
    for _ in range(2):
        d = d + sel_flow_once(reference.warp(frames[2], d), frames[3])
    return frames, masks, pan, qv, d


def test_sel_matches_cg_on_the_same_quadratic(clip):
    frames = clip[0]
    Ix, Iy, It = reference.hs_terms(frames[2], frames[3])
    gap = np.max(np.abs(sel_flow_once(frames[2], frames[3])
                        - reference.hs_cg(Ix, Iy, It, lam=LAM)))
    assert gap < 1e-3


def test_flow_recovers_the_true_motion(clip):
    frames, masks, pan, qv, d = clip
    epe = np.linalg.norm(d - reference.gt_flow(masks, pan, qv, 2), axis=-1)
    assert float(np.median(epe[~masks[3]])) < 0.25


def test_prediction_ladder(clip):
    frames, _, _, _, d = clip
    p0 = reference.psnr(frames[2], frames[3])
    p1 = reference.psnr(reference.warp(frames[2], d), frames[3])
    assert p1 - p0 > 8


def test_block_motion_keeps_the_rate_win(clip):
    frames, _, _, _, d = clip
    I1, I2 = frames[2], frames[3]
    intra = reference.entropy(I2)
    dense = sum(reference.entropy(np.round(d[..., k] * 8), step=1)
                for k in range(2))
    r1 = reference.entropy(I2 - reference.warp(I1, d))
    assert r1 < 0.4 * intra                      # prediction collapses the rate
    assert r1 + dense > 0.8 * intra              # dense motion gives it back
    dblk, q = reference.block_motion(d)
    rb = reference.entropy(I2 - reference.warp(I1, dblk))
    mb = sum(reference.entropy(q[..., k], step=1) for k in range(2)) \
        * q[..., 0].size / I2.size
    assert rb + mb < 0.5 * intra
    assert mb < 0.02 * intra
