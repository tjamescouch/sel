"""Train the three attention variants on the dual-lag corpus, check the
routed one against an independent numpy replica and count-based
entropy yardsticks, and draw the routing map (router.png).

    python examples/files/router/run.py          # ~30 s; writes router.png
    python examples/files/router/run.py --no-plot
"""
import pathlib
import subprocess
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    t0 = time.time()
    if not (here / "duallag.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    p = sel.Program((here / "router.sel").read_text(), base_dir=str(here))
    wits = {}
    for name in ("fit", "fitp", "fitd"):
        wits[name] = p.run(name)
    losses = {k: float(np.asarray(p.eval(e)))
              for k, e in (("route", "loss"), ("pool", "lossp"), ("dense", "lossd"))}
    for k, v in losses.items():
        print(f"{k:<6} test {v:.4f} nats")
    print(f"[{time.time() - t0:.1f} s for all three]")
    return p, wits, losses


def check(p, wits, losses):
    s = reference.encode((here / "duallag.txt").read_text())

    # 1. yardsticks: what the corpus allows
    chance = np.log(4.0)
    h1 = reference.cond_entropy(s, (1,))
    oracle = reference.cond_entropy(s, reference.LAGS)
    print(f"chance {chance:.4f}   bigram {h1:.4f}   two-lag oracle {oracle:.4f}")
    assert h1 > 1.38, h1                      # one token of context is worthless
    assert losses["route"] < 1.05             # routing retrieves the far lag
    assert losses["route"] < losses["pool"] - 0.03   # pooling is the bottleneck
    assert losses["route"] > oracle           # the causal mask leaks nothing

    # 2. the solved model IS the maths: an independent numpy forward pass
    w = wits["fit"].values
    idx = s[5000:5000 + reference.L]
    gap = float(np.max(np.abs(
        reference.route_forward(w, idx)
        - np.asarray(p.fn("net")(np.asarray(idx, dtype=np.int32))))))
    print(f"numpy replica max |d logits| = {gap:.2e}")
    assert gap < 1e-9, gap

    # 3. the router's choices are binary and they explain the loss
    # profile position by position: where it picks the block holding
    # the far source (j = i-9), the per-position loss sits at the
    # oracle; where it misses, the far lag is unreachable and the
    # loss sits near chance
    rm = reference.route_map(w, s, range(18000, 18200))
    po = {i: float(rm[i, reference.oracle_block(i)]) for i in range(9, reference.L)}
    hit = [i for i, v in po.items() if v > 0.5]
    miss = [i for i, v in po.items() if v <= 0.5]
    pp = np.asarray(p.eval("picture"), dtype=float)
    print(f"router right at {len(hit)}/15 positions; "
          f"loss there {max(pp[hit]):.3f} max, elsewhere {min(pp[miss]):.3f} min")
    assert len(hit) >= 8
    assert max(pp[hit]) < 0.6          # right block -> near-oracle loss
    assert min(pp[miss]) > 0.95        # wrong block -> near chance
    assert max(pp[:9]) > 1.3           # the far source is out of reach: chance

    # 4. routing is already hard: forcing the temperature to ~0 (top-1
    # blocks) leaves the held-out loss unchanged
    hard_w = {k: np.asarray(v) for k, v in w.items()}
    hard_w["route0.log_tc"] = np.array([np.log(0.01 / np.sqrt(reference.DK))])
    src = (here / "router.sel").read_text().replace(
        "fit via adam(0.01, 2000) batch 32",
        "fit via adam(0.0, 1) batch 32", 1)
    p2 = sel.Program(src, base_dir=str(here))
    p2.run("fit", start=hard_w)
    hard = float(np.asarray(p2.eval("loss")))
    print(f"hard-routed (top-1) test {hard:.4f}  gap {hard - losses['route']:+.5f}")
    assert abs(hard - losses["route"]) < 1e-3

    # 5. and the knob is live the other way: FLATTENING the routing
    # temperature (every admissible block weighted alike) costs real
    # nats -- measured here, not asserted from memory (F87)
    flat_w = {k: np.asarray(v) for k, v in w.items()}
    flat_w["route0.log_tc"] = np.array([np.log(1e4)])
    p3 = sel.Program(src, base_dir=str(here))
    p3.run("fit", start=flat_w)
    flat = float(np.asarray(p3.eval("loss")))
    print(f"flat-routed test {flat:.4f}  cost {flat - losses['route']:+.4f}")
    assert flat > losses["route"] + 0.2
    return rm


def draw(p, losses, rm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=160,
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    im = ax.imshow(rm.T, cmap="viridis", aspect="auto", origin="lower",
                   vmin=0.0, extent=(-0.5, reference.L - 0.5, -0.5, reference.K - 0.5))
    oi = np.arange(9, reference.L)
    ax.plot(oi, [reference.oracle_block(i) for i in oi], "o", ms=5,
            mfc="none", mec="#ff6b6b", mew=1.6, label="block holding the far source")
    ax.set_xlabel("query position $i$")
    ax.set_ylabel("block $b$")
    ax.set_title("where the router sends each query\n(mean $\\pi(b\\,|\\,i)$ over 200 held-out windows)",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax = axes[1]
    names = ["route", "dense", "pool"]
    vals = [losses[n] for n in names]
    bars = ax.bar(names, vals, color=["#1f77b4", "#7f7f7f", "#d62728"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                ha="center", fontsize=9)
    ax.axhline(np.log(4.0), color="0.4", lw=1.0, ls=":")
    ax.text(2.42, np.log(4.0), " chance / bigram", fontsize=8, va="center")
    ax.axhline(0.3488, color="0.4", lw=1.0, ls="--")
    ax.text(2.42, 0.3488, " two-lag oracle", fontsize=8, va="center")
    ax.set_xlim(-0.5, 3.4)
    ax.set_ylim(0.0, 1.55)
    ax.set_ylabel("held-out nats / char")
    ax.set_title("the same summaries, used two ways:\nrouting reads the far block; pooling blurs it",
                 fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("attention that routes: the pooled summary picks the block, "
                 "exact attention reads it", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = here / "router.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    p, wits, losses = solve()
    rm = check(p, wits, losses)
    if "--no-plot" not in sys.argv:
        draw(p, losses, rm)
