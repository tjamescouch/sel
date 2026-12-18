"""Run GRPO itself (the base variant, three seeds), check the exact starting
reward, and (if matplotlib is installed) draw the learning curves and the
final policy.

    python examples/files/grpo/run.py          # about 30 s; writes grpo.png

For the eleven-variant comparison across 8 seeds, see variants.py.
"""
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
from variants import make_task  # noqa: E402  (the shared testbed)

import sel  # noqa: E402

SEEDS = [0, 1, 2]
SRC = (HERE / "grpo.sel").read_text()

data = make_task()
curves, final = [], None
for s in SEEDS:
    p = sel.Program(SRC, data=data, seed=s)
    curve = np.asarray(p.eval("curve"))
    # iterate 0 is the reference policy: uniform over K answers, one of which
    # pays 1 -- its exact expected reward is 1/K
    assert abs(curve[0] - 1.0 / data["K"]) < 1e-9
    curves.append(curve)
    if s == SEEDS[0]:
        final = np.asarray(p.eval("th"))[-1]
    print(f"seed {s}: reward {curve[0]:.3f} -> {curve[-1]:.3f} over {len(curve) - 1} iterations")

curves = np.stack(curves)
print(f"mean final reward {curves[:, -1].mean():.3f} "
      f"(a policy that always answers correctly scores 1.0)")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

P = np.exp(final - final.max(axis=1, keepdims=True))
P /= P.sum(axis=1, keepdims=True)                     # pi(W, c) = softmax of W[c]
correct = np.argmax(data["r"], axis=1)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=160,
                              gridspec_kw={"width_ratios": [1.25, 1.0]})
for s, c in zip(SEEDS, curves):
    ax.plot(range(len(c)), c, color="#2a6f97", lw=1.1, alpha=0.45)
ax.plot(range(curves.shape[1]), curves.mean(axis=0), color="#2a6f97", lw=2.6,
        label=f"GRPO, mean of {len(SEEDS)} seeds (G = {data['G']})")
ax.axhline(1.0, color="black", ls="--", lw=1, label="always correct (1.0)")
ax.axhline(1.0 / data["K"], color="0.5", ls=":", lw=1,
           label=f"reference W0 (uniform, 1/{data['K']})")
ax.set_xlabel("policy iteration k")
ax.set_ylabel("exact expected reward of th[k]")
ax.set_title("th[k] = @+[W] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)")
ax.legend(loc="center right", fontsize=9, framealpha=0.9)
ax.grid(alpha=0.25)
ax.set_ylim(0, 1.05)

im = ax2.imshow(P, cmap="magma", vmin=0, vmax=1, aspect="auto")
ax2.plot(correct, np.arange(len(correct)), "o", ms=4.5, mfc="none",
         mec="#43d9c0", mew=1.3, label="the one correct answer")
ax2.set_xlabel("answer a")
ax2.set_ylabel("prompt c")
ax2.set_title("The final policy pi(a | c), seed 0")
ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03, label="probability")
fig.tight_layout()
fig.savefig(HERE / "grpo.png")
print(f"wrote {HERE / 'grpo.png'}")
