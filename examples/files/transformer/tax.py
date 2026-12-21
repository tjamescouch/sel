"""No tax for being declarative: the SEL transformer against a
hand-written jax.numpy twin, same task, same seed policy.

    python examples/files/transformer/tax.py

The twin mirrors transformer.sel exactly: embedding + learned
positional table, one causal softmax(q.k/sqrt(dk)) attention block
with residual, one relu MLP block with residual, layer-normalized
readout, cross-entropy per position averaged over the window. The
seed POLICY matches SEL's, not its key stream: matrices start
normal/sqrt(fan_in) ("glorot" in sel/values.py), vectors start at
zero, minibatches of 32 are drawn uniformly with replacement, adam is
the textbook rule (b1 0.9, b2 0.999, eps 1e-8, bias-corrected) at the
same lr, and the split is SEL's own contiguous window split (reused
from sel.data, so neither side's test tokens leak into training).

Timing is honest about jit caches: every cell runs in its own fresh
process (an in-process rerun reuses jax's compile cache and flatters
whichever side runs second).
Each side's clock covers everything a user waits for: importing its
libraries (JAX, and for SEL, sel), building, training. Until 2026-12-20
the twin's clock started after JAX was imported and SEL's before, which
charged SEL alone about half a second. Reading the data is charged to SEL
only: the twin borrows SEL's split, so that time is not its own.
Two step counts per side separate the FIXED cost (load + trace +
compile + the witness's full-batch measurement) from the MARGINAL
cost per training step. Both sides train inside one compiled loop.
The end-to-end ratio at the example's own 500 steps is the user's
experience of it. A cell's time is the faster of two runs.

Measured 2026-12-20 (Apple M3 Ultra, JAX 0.10.2, cold processes, three
rounds): 1.29x, 1.30x and 1.33x end to end at 500 steps (2.5s against
1.9s), inside the 1.5x bar. A step costs SEL about 1.25x the twin's
(0.29 ms against 0.23 ms; 1.21x to 1.28x between rounds, so no bar is
claimed for it). With SEL_CACHE set, a later run takes 1.6s to 1.7s,
0.83x to 0.88x of the twin's; that is reported, not the bar, since the
twin keeps no cache. With the uneven clocks this file read 1.91x the
same day (2.4s against 1.2s). An earlier version called the twin's step
from a Python loop and reported 0.68x a step: that difference was the
loop's dispatch, not anything SEL does faster.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

here = pathlib.Path(__file__).parent
V, L, DM, DK, DH = 4, 12, 16, 8, 32
LR, BATCH = 0.01, 32
STEPS = 500          # transformer.sel's own count
STEPS_FAR = 20000    # the second point that separates fixed from marginal


def data_splits():
    from sel.data import read_text, test, train, windows
    if not (here / "markov2.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")],
                       check=True)
    C = read_text(str(here / "markov2.txt"))
    D = windows(C, L)
    xs_tr, ys_tr = (np.asarray(a) for a in train(D, 0.9).arrays)
    xs_te, ys_te = (np.asarray(a) for a in test(D, 0.9).arrays)
    return xs_tr, ys_tr, xs_te, ys_te


# ------------------------------------------------------- the jax twin
def _twin_cell(steps: int, seed: int):
    t_import = time.perf_counter()
    import jax
    import jax.flatten_util
    import jax.numpy as jnp
    t_import = time.perf_counter() - t_import

    # the split is SEL's, so reading it is not charged to the twin
    xs_tr, ys_tr, xs_te, ys_te = data_splits()
    t0 = time.perf_counter()

    def glorot(k, shape):           # sel/values.py: normal / sqrt(fan_in)
        return jax.random.normal(k, shape) / np.sqrt(shape[-1])

    ks = jax.random.split(jax.random.PRNGKey(100 + seed), 8)
    params = {
        "Em": glorot(ks[0], (V, DM)), "P": glorot(ks[1], (L, DM)),
        "Wq": glorot(ks[2], (DK, DM)), "Wk": glorot(ks[3], (DK, DM)),
        "Wv": glorot(ks[4], (DM, DM)), "W1": glorot(ks[5], (DH, DM)),
        "b1": jnp.zeros(DH), "W2": glorot(ks[6], (DM, DH)),
        "b2": jnp.zeros(DM), "Wo": glorot(ks[7], (V, DM)),
    }
    flat, unravel = jax.flatten_util.ravel_pytree(params)
    mask = jnp.where(jnp.arange(L)[None, :] > jnp.arange(L)[:, None],
                     1e9, 0.0)

    def forward(p, x):               # x: [L] int32 -> logits [L, V]
        h = p["Em"][x] + p["P"]
        q, k, v = h @ p["Wq"].T, h @ p["Wk"].T, h @ p["Wv"].T
        w = jax.nn.softmax((q @ k.T - mask) / np.sqrt(DK), axis=-1)
        h = h + w @ v
        h = h + jax.nn.relu(h @ p["W1"].T + p["b1"]) @ p["W2"].T + p["b2"]
        mu = jnp.mean(h, axis=-1, keepdims=True)
        var = jnp.var(h, axis=-1, keepdims=True)
        return ((h - mu) / jnp.sqrt(var + 1e-5)) @ p["Wo"].T

    def window_loss(p, x, y):
        lp = jax.nn.log_softmax(forward(p, x))
        return -jnp.mean(lp[jnp.arange(L), y])

    def batch_loss(theta, xb, yb):
        p = unravel(theta)
        return jnp.mean(jax.vmap(lambda x, y: window_loss(p, x, y))(xb, yb))

    vg = jax.value_and_grad(batch_loss)
    b1, b2, eps = 0.9, 0.999, 1e-8

    xs_j, ys_j = jnp.asarray(xs_tr), jnp.asarray(ys_tr)
    base = jax.random.PRNGKey(seed)

    def step(carry, t):
        theta, m, v = carry
        idx = jax.random.randint(jax.random.fold_in(base, t), (BATCH,),
                                 0, xs_tr.shape[0])
        _, g = vg(theta, xs_j[idx], ys_j[idx])
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        tf = t.astype(theta.dtype)
        mh, vh = m / (1 - b1 ** tf), v / (1 - b2 ** tf)
        return (theta - LR * mh / (jnp.sqrt(vh) + eps), m, v), None

    # the whole run is one compiled loop, as it is on SEL's side: a Python
    # loop around a compiled step pays a dispatch per step, and that cost is
    # the loop's, not the model's
    zeros = jnp.zeros_like(flat)
    (flat, _, _), _ = jax.jit(lambda c: jax.lax.scan(
        step, c, jnp.arange(1, steps + 1)))((flat, zeros, zeros))
    flat.block_until_ready()
    secs = time.perf_counter() - t0 + t_import
    p = unravel(flat)
    lo = float(jnp.mean(jax.vmap(
        lambda x, y: window_loss(p, x, y))(jnp.asarray(xs_te),
                                           jnp.asarray(ys_te))))
    return secs, lo


def _sel_cell(steps: int):
    t0 = time.perf_counter()
    import sel
    p = sel.load(here / "transformer.sel")
    p.run("fit", via=f"adam({LR}, {steps}) batch {BATCH}")
    secs = time.perf_counter() - t0
    lo = float(np.asarray(p.eval("loss")))
    return secs, lo


def _cell(args, runs=1, env=None):
    """A fresh-process measurement, printed as 'secs loss'; the faster of
    `runs`, since another program's load only ever adds time."""
    if runs > 1:
        return min(_cell(args, env=env) for _ in range(runs))
    out = subprocess.run([sys.executable, str(here / "tax.py"), *args],
                         capture_output=True, text=True, check=True,
                         env=None if env is None else {**os.environ, **env})
    secs, lo = out.stdout.strip().split()[-2:]
    return float(secs), float(lo)


def main():
    data_splits()        # writes markov2.txt on a fresh checkout, before any cell reads it
    sel5 = _cell(["cell", "sel", str(STEPS)], 2)
    self_ = _cell(["cell", "sel", str(STEPS_FAR)], 2)
    twin5 = _cell(["cell", "twin", str(STEPS), "0"], 2)
    twinf = _cell(["cell", "twin", str(STEPS_FAR), "0"], 2)
    band = [twin5[1]] + [_cell(["cell", "twin", str(STEPS), str(s)])[1]
                         for s in (1, 2)]

    # not the bar: a later run of the same program, with SEL keeping its
    # compiled code on disk (SEL_CACHE). The twin has no such cache.
    with tempfile.TemporaryDirectory() as cache:
        _cell(["cell", "sel", str(STEPS)], env={"SEL_CACHE": cache})
        again = _cell(["cell", "sel", str(STEPS)], 2, env={"SEL_CACHE": cache})

    sel_marg = (self_[0] - sel5[0]) / (STEPS_FAR - STEPS)
    twin_marg = (twinf[0] - twin5[0]) / (STEPS_FAR - STEPS)
    r_end = sel5[0] / twin5[0]
    r_marg = sel_marg / twin_marg

    print(f"held-out: SEL {sel5[1]:.4f} vs twin [{min(band):.4f}, "
          f"{max(band):.4f}] over 3 seeds")
    print(f"end-to-end at {STEPS} steps: SEL {sel5[0]:.1f}s vs twin "
          f"{twin5[0]:.1f}s -> {r_end:.2f}x (THESIS T5 bar: 1.5x)")
    print(f"a later run with SEL_CACHE set: SEL {again[0]:.1f}s "
          f"-> {again[0] / twin5[0]:.2f}x (reported, not the bar)")
    print(f"marginal per step: SEL {1e3 * sel_marg:.2f} ms vs twin "
          f"{1e3 * twin_marg:.2f} ms -> {r_marg:.2f}x")
    print(f"fixed cost: SEL {sel5[0] - STEPS * sel_marg:.1f}s vs twin "
          f"{twin5[0] - STEPS * twin_marg:.1f}s "
          "(load + trace + compile + the witness's full-batch measure)")
    return {"sel_loss": sel5[1], "band": band, "end_ratio": r_end,
            "again_ratio": again[0] / twin5[0],
            "marginal_ratio": r_marg}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cell":
        if sys.argv[2] == "sel":
            secs, lo = _sel_cell(int(sys.argv[3]))
        else:
            secs, lo = _twin_cell(int(sys.argv[3]), int(sys.argv[4]))
        print(f"{secs:.3f} {lo:.5f}")
    else:
        main()
