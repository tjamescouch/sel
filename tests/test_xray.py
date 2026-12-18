"""The xray example: beam quality identifiable, line share not -- the
README claims, pinned."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "xray"
_spec = importlib.util.spec_from_file_location("xray_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_beam_quality_identifiable_line_share_not():
    z = np.load(here / "xray.npz")
    base = dict(Ev=z["E"], kram=z["kram"], lines=z["lines"],
                KA=z["KA"], KC=z["KC"], mA=z["m_al"], mC=z["m_cu"],
                sg=float(z["sigma"]), K=int(z["E"].size))
    src = (here / "xray.sel").read_text()
    E, W_Q = z["E"], z["W_Q"]
    shares = {}
    for lam in (30.0, 1000.0):
        p = sel.Program(src, data=dict(base, lam=lam))
        w = p.run("fit")
        assert w.converged and w.certified, f"lam={lam}: {w.note}"
        sp = np.asarray(w["p"]) ** 2 * z["kram"] + float(w["b"]) ** 2 * z["lines"]
        sl = float(w["b"]) ** 2 * z["lines"]
        pa, pc = z["KA"] @ sp, z["KC"] @ sp
        res = np.concatenate([pa / pa[0] - z["m_al"], pc / pc[0] - z["m_cu"]])
        # fits inside the noise
        assert float(np.sqrt(np.mean(res ** 2))) < float(z["sigma"])
        # beam quality recovered
        assert abs(reference.hvl(E, W_Q, sp, "al", 1) - z["truth_hvl1"]) / z["truth_hvl1"] < 0.005
        assert abs(reference.hvl(E, W_Q, sp, "al", 2) - z["truth_hvl2"]) / z["truth_hvl2"] < 0.01
        assert abs(reference.mean_energy(E, W_Q, sp) - z["truth_mean"]) / z["truth_mean"] < 0.005
        shares[lam] = reference.line_share(E, W_Q, sp, sl)
    # the negative result: the line share follows the prior, not the data
    assert abs(shares[30.0] - shares[1000.0]) > 0.15


def test_the_generator_is_reproducible():
    # the committed npz is seed-0 deterministic: the truth summaries in
    # it must match what reference.py computes from the stored spectrum
    z = np.load(here / "xray.npz")
    E, W_Q = z["E"], z["W_Q"]
    assert abs(reference.hvl(E, W_Q, z["truth"], "al", 1) - z["truth_hvl1"]) < 1e-9
    assert abs(reference.mean_energy(E, W_Q, z["truth"]) - z["truth_mean"]) < 1e-9
    # and the tungsten K edge is where NIST puts it
    assert reference.mu("w", 69.6) / reference.mu("w", 69.4) > 4.0
