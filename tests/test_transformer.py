"""The transformer example: attention reaches back, the causal mask does not
leak, and the compiled code reproduces the interpreter."""
import importlib.util
import pathlib
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
from sel.compiler import compile_file  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "transformer"


@pytest.fixture(scope="module")
def trained():
    if not (EX / "markov2.txt").exists():
        subprocess.run([sys.executable, str(EX / "make_data.py")], check=True)
    p = sel.load(EX / "transformer.sel")
    w = p.run("fit")
    return p, w


def cond_entropy(s, order):
    ctx, joint = Counter(), Counter()
    for k in range(order, len(s)):
        c = tuple(int(t) for t in s[k - order:k])
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(m * np.log(m / ctx[c]) for (c, _), m in joint.items()) / n


def test_beats_bigram_without_leaking_the_future(trained):
    p, _ = trained
    s = p["C"].encode((EX / "markov2.txt").read_text())
    h1, h2 = cond_entropy(s, 1), cond_entropy(s, 2)
    loss = float(np.asarray(p.eval("loss")))
    # beating the bigram optimum proves attention reaches at least two back
    assert loss < h1 - 0.1
    # the targets sit inside the input window: beating the order-2 oracle
    # is what a leaking causal mask would look like
    assert h2 - 0.05 < loss < h2 + 0.25


def test_compiled_training_matches_interpreter(trained, tmp_path):
    p, w = trained
    out = tmp_path / "transformer_c.py"
    compile_file(EX / "transformer.sel", out=str(out), strict=True)
    spec = importlib.util.spec_from_file_location("transformer_c", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ns = m.program(base_dir=str(EX))
    params, _ = ns.fit_solve()
    assert float(ns.fit_objective(params)) == pytest.approx(w.objective, rel=1e-9)


def test_no_tax_for_being_declarative():
    """sel2rtl THESIS.md T5: the SEL transformer against a hand-written
    jax.numpy twin, same task, same seed policy. Pins the held-out
    loss inside the twin's own seed spread. The timings are printed,
    not claimed: with both clocks covering their imports, 500 steps take
    about 1.3x the twin's time, inside the 1.5x bar, and a step about
    1.25x. (A 1.5x bar on the step stood here while the twin paid for a
    Python loop; it was the loop that kept SEL under it.) What is left
    is a guard against a step that becomes several times slower."""
    spec = importlib.util.spec_from_file_location("tax", EX / "tax.py")
    tax = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tax)
    r = tax.main()
    lo, hi = min(r["band"]), max(r["band"])
    assert lo - 0.02 <= r["sel_loss"] <= hi + 0.02, r
    assert r["marginal_ratio"] < 2.5, r


def test_cached_decoding_matches_the_unchanged_model():
    """The hand-written k/v-cache decode replays the trained block
    from the witness's module parameters and must match the UNCHANGED
    model's logits at every step (the causal mask makes the padded
    window exact at real positions)."""
    spec = importlib.util.spec_from_file_location("decode", EX / "decode.py")
    decode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decode)
    r = decode.main()
    assert r["steps"] == 6
    assert r["cached_evals"] < r["model_evals"] / 4


def test_the_startup_split_accounts_for_the_whole_solve(capsys):
    # startup.py asserts that its phases sum to the measured total
    spec = importlib.util.spec_from_file_location("startup", EX / "startup.py")
    startup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(startup)
    startup.main(1)
    out = capsys.readouterr().out
    assert "1 step(s)" in out and "500 step(s)" in out
