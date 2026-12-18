"""The diffusion example: the sel-trained denoiser, sampled by the
sel-free reverse loop (examples/files/diffusion/reference.py), produces the
class it is conditioned on."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "diffusion"

_spec = importlib.util.spec_from_file_location("diffusion_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


@pytest.mark.parametrize("mode,seed,bound", [("8x8", 7, 0.13), ("32x32", 19, 0.12)])
def test_conditioning_works(mode, seed, bound):
    Xin, Yeps, scale = reference.build_training_data(mode, n_rows=8192, seed=seed)
    p = sel.load(EX / "ddpm.sel",
                 data={"Xin": Xin, "Yeps": Yeps, "Din": Xin.shape[1], "Dout": Yeps.shape[1]})
    w = p.run("fit")
    assert float(w.objective) < bound
    net = p.fn("net")

    rng = np.random.default_rng(123)
    templates = reference.class_templates(mode)
    hits = 0
    for cls in range(4):
        for _ in range(8):
            x, _ = reference.sample_ddpm(net, cls, rng)
            img = x.reshape(8, 8) if mode == "8x8" \
                else reference.idct2_from_truncated(x * scale, n=32, k=8)
            hits += reference.classify(img, templates) == cls
    assert hits >= 28
