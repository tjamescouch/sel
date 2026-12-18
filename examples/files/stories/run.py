"""Train the TinyStories transformer, about twelve minutes on an M3 Ultra CPU,
watching the model pass from noise through words to sentences; check the solved
model logit for logit against an independent numpy forward pass (reference.py) and against
count-based n-gram yardsticks; draw the loss curve and the samples.

    python examples/files/stories/run.py              # about 12 minutes; writes stories.png
    python examples/files/stories/run.py --quick      # a few minutes, tiny budget, same pipeline
"""
import os
import pathlib
import sys
import time

# chunk sel's measured objective/gradient passes: at this model size an
# unchunked 1024-window measurement would peak near 30 GB
os.environ.setdefault("SEL_CHUNK", "128")

import numpy as np

import reference
import sel
from sel import data as seldata

here = pathlib.Path(__file__).parent

L, BATCH = 128, 64
QUICK = "--quick" in sys.argv
SEGMENTS = 2 if QUICK else 6
STEPS = 30 if QUICK else 350          # per segment, at the via line's learning rate
HOLD = 262144                         # held-out: the last 256k characters of the stream
SAMPLE_CHARS = 280


# ---------------------------------------------------------------- setup

def setup():
    raw = open(seldata.fetch("tinystories"), encoding="utf-8").read()
    text = reference.normalize(raw)
    vocab = sorted(set(text))
    index = {c: i for i, c in enumerate(vocab)}
    ids = np.array([index[c] for c in text], dtype=np.int32)
    tr, te = ids[:-HOLD], ids[-HOLD:]
    print(f"corpus: {len(ids):,} characters, vocabulary {len(vocab)}; "
          f"training on {len(tr):,}, holding out {len(te):,}")

    # held-out windows, strided over the whole tail
    ks = np.arange(256) * ((len(te) - L - 1) // 256)
    Xte = np.stack([te[k:k + L] for k in ks])
    Yte = np.stack([te[k + 1:k + L + 1] for k in ks])

    # the sampling prompt: a window from the held-out tail that ends just as
    # a story begins, so every checkpoint continues the same opening
    tail = text[-HOLD:]
    cut = tail.index("\n\nOnce upon a time", 4 * L) + len("\n\nOnce upon a time, ")
    prompt = np.array([index[c] for c in tail[cut - L:cut]], dtype=np.int32)
    return dict(text=text, vocab=vocab, tr=tr, te=te, Xte=Xte, Yte=Yte, prompt=prompt)


# ---------------------------------------------------------------- solve

def solve(d):
    p = sel.Program((here / "stories.sel").read_text(),
                    data=dict(Str=d["tr"], Xte=d["Xte"], Yte=d["Yte"],
                              V=len(d["vocab"])))
    decode = lambda ids: "".join(d["vocab"][i] for i in ids)
    history, samples, params = [], [], None
    t0 = time.time()
    for seg in range(1, SEGMENTS + 1):
        w = p.run("fit", via=f"adam(0.001, {STEPS}) batch {BATCH} measure 1024")
        params = {k: np.asarray(v) for k, v in w.values.items() if "." in k}
        held = float(np.asarray(p.eval("loss")))
        toks = seg * STEPS * BATCH * L
        history.append((toks, w.objective, held))
        text = decode(reference.sample(params, d["prompt"], SAMPLE_CHARS,
                                       np.random.default_rng(seg)))
        samples.append((toks, text))
        print(f"[{time.time() - t0:6.0f} s] {toks:>10,} chars seen   "
              f"train {w.objective:.3f}   held-out {held:.3f} nats/char")
        print("    " + text.replace("\n", " / ")[:150])
    print(w)                              # the final witness, precision stamp and all
    return p, w, params, history, samples


# ---------------------------------------------------------------- check

def check(p, w, params, d):
    # 1. the solved model, replayed by an independent numpy forward pass,
    # gives the same held-out loss to float precision
    sel_loss = float(np.asarray(p.eval("loss")))
    ref_loss = reference.loss(params, d["Xte"], d["Yte"])
    print(f"held-out loss: SEL {sel_loss:.12f}, numpy forward {ref_loss:.12f} "
          f"(diff {abs(sel_loss - ref_loss):.1e})")
    # the numpy replay always runs in float64; under SEL_F32=1 the sel side
    # computes in f32, so agreement is at f32 resolution, not 1e-12
    from sel.values import PRECISION
    assert abs(sel_loss - ref_loss) < (1e-8 if PRECISION.name == "float64" else 1e-3)

    # 2. the classical yardsticks: smoothed n-gram counts of the full
    # training stream, scored on the same held-out tail
    marks = {}
    for order in (2, 3, 4):
        t0 = time.time()
        marks[order] = reference.ngram_loss(d["tr"], d["te"], order, len(d["vocab"]))
        print(f"{order}-gram counts of the training stream: "
              f"{marks[order]:.3f} nats/char on the held-out tail "
              f"({time.time() - t0:.0f} s)")
    if not QUICK:
        assert sel_loss < marks[4], "twelve minutes of attention should beat counting"
    return marks


# ----------------------------------------------------------------- draw

def draw(d, history, samples, marks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    toks = [h[0] for h in history]
    fig, (ax, axs) = plt.subplots(1, 2, figsize=(13.2, 6.0), dpi=160,
                                  gridspec_kw={"width_ratios": [1, 1.35]})
    ax.plot(toks, [h[1] for h in history], "o-", color="0.6", lw=1.6,
            label="training windows")
    ax.plot(toks, [h[2] for h in history], "o-", color="#2a6f97", lw=2.0,
            label="held-out tail")
    for order, c in zip((2, 3, 4), ("0.85", "0.75", "0.6")):
        ax.axhline(marks[order], color=c, ls="--", lw=1.1)
        ax.text(toks[-1], marks[order] + 0.01, f"{order}-gram counts",
                ha="right", fontsize=8, color="0.4")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M")
    ax.set_xlabel("characters seen")
    ax.set_ylabel("next-character loss (nats)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("the loss, past every n-gram yardstick", fontsize=10, color="0.35")

    axs.set_axis_off()
    axs.set_title("the same prompt, continued at each checkpoint",
                  fontsize=10, color="0.35")
    n = len(samples)
    for k, (tk, text) in enumerate(samples):
        y = 1.0 - (k + 0.12) / n
        axs.text(0.0, y, f"{tk / 1e6:.1f}M chars seen", fontsize=7.5,
                 color="#2a6f97", family="monospace", va="top",
                 transform=axs.transAxes)
        body = text.replace("\n", " ")
        lines = [body[i:i + 76] for i in range(0, min(len(body), 228), 76)]
        axs.text(0.0, y - 0.035, "\n".join(lines), fontsize=7.5, color="0.2",
                 family="monospace", va="top", transform=axs.transAxes)

    fig.suptitle('the transformer as a selection: "...Once upon a time, " -- '
                 "attention is %[j] score, trained as one argmin", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.1, wspace=0.08)
    fig.savefig(here / "stories.png")
    print(f"wrote {here / 'stories.png'}")


if __name__ == "__main__":
    d = setup()
    p, w, params, history, samples = solve(d)
    marks = check(p, w, params, d)
    if "--no-plot" not in sys.argv:
        draw(d, history, samples, marks)
