""""How" is separate from "what": cached decoding as a schedule, the
.sel model unchanged (sel2rtl THESIS.md T6).

    python examples/files/transformer/decode.py

The technique: decode a growing context with a k/v cache -- each new
token computes its OWN query, key and value and attends over the
cached keys, instead of re-running every position. The model makes
this expressible without touching it: the causal mask means a window
padded past the current length gives exactly the right logits at the
last real position, so the unchanged `net` referees every cached
step. (The cache is valid while the context GROWS, because learned
absolute positions never move under it; a SLIDING window re-positions
every token each step, so there the cache is semantically void --
that boundary is the model's, not the schedule's.)

The schedule is this file: it reads the trained witness's module
parameters by their qualified names (attn0.Wq, ...), replays the
block incrementally in numpy, and asserts the logits equal the
unchanged model's at every step. Compiler changes needed: ZERO --
which is T6's pass condition. Work counted structurally: the cached
step evaluates 1 position against the model's L.
"""
import pathlib
import sys

import numpy as np

import sel

here = pathlib.Path(__file__).parent
L, PROMPT = 12, 6


def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


def layernorm(h):
    return (h - h.mean()) / np.sqrt(h.var() + 1e-5)


def main():
    p = sel.load(here / "transformer.sel")
    w = p.run("fit")
    g = {k.split(".")[1]: np.asarray(v, dtype=np.float64)
         for k, v in w.values.items() if "." in k}
    net = p.fn("net")
    dk = g["Wq"].shape[0]

    # the prompt: the corpus's own opening tokens
    C = p["C"]
    s = C.encode((here / "markov2.txt").read_text())
    ids = [int(t) for t in s[:PROMPT]]

    # ---- the cache: one (key, value, post-attention h) per position
    keys, vals, hs = [], [], []

    def cached_step(tok, pos):
        """One new token: compute ITS q/k/v, attend over the cache."""
        h = g["Em"][tok] + g["P"][pos]
        q, k, v = g["Wq"] @ h, g["Wk"] @ h, g["Wv"] @ h
        keys.append(k)
        vals.append(v)
        sc = np.array([q @ kk for kk in keys]) / np.sqrt(dk)
        h = h + softmax(sc) @ np.array(vals)
        h = h + g["W2"] @ np.maximum(g["W1"] @ h + g["b1"], 0.0) + g["b2"]
        hs.append(h)
        return g["Wo"] @ layernorm(h)

    # warm the cache on the prompt, then decode greedily to the window
    cached_evals = 0
    logits = None
    for pos, tok in enumerate(ids):
        logits = cached_step(tok, pos)
        cached_evals += 1
    steps = 0
    while len(ids) < L:
        nxt = int(np.argmax(logits))
        ids.append(nxt)
        logits = cached_step(nxt, len(ids) - 1)
        cached_evals += 1
        steps += 1

        # the referee: the UNCHANGED model on the padded window --
        # the causal mask makes the padding invisible at real positions
        padded = np.array(ids + [0] * (L - len(ids)), dtype=np.int32)
        ref = np.asarray(net(padded), dtype=np.float64)[len(ids) - 1]
        err = float(np.max(np.abs(logits - ref)))
        assert err < 1e-6, (steps, err)
        print(f"step {steps}: token {nxt}, cached logits match the "
              f"model's to {err:.1e}")

    print(f"\ndecoded {steps} tokens; the cache evaluated "
          f"{cached_evals} positions, the model evaluates "
          f"{(steps + 1) * L} for the same tokens")
    print("compiler changes needed: zero -- the schedule is this file, "
          "the model is transformer.sel, unchanged, and it referees "
          "every step")
    return {"steps": steps, "cached_evals": cached_evals,
            "model_evals": (steps + 1) * L}


if __name__ == "__main__":
    main()
