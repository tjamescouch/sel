"""Run the post-training zoo: solve every method, cross-check each
preference loss against an independent scipy optimisation, print the league
table, and (if matplotlib is installed) draw the reward-vs-KL frontier.

    python examples/files/zoo/run.py           # about 30 s; writes zoo.png
"""
import pathlib
import subprocess
import sys

import numpy as np
import scipy.optimize as so
from scipy.special import logsumexp

import sel

HERE = pathlib.Path(__file__).parent
if not (HERE / "data.npz").exists():
    subprocess.run([sys.executable, str(HERE / "make_data.py")], check=True)
with np.load(HERE / "data.npz") as z:
    DATA = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
R, W0 = DATA["zoo_r"], DATA["zoo_W0"]


def logprobs(W):
    return W - logsumexp(W, axis=1, keepdims=True)


def reward_of(W):
    return float(np.mean(np.sum(np.exp(logprobs(W)) * R, axis=1)))


def kl_of(W):
    lp, lp0 = logprobs(W), logprobs(W0)
    return float(np.mean(np.sum(np.exp(lp) * (lp - lp0), axis=1)))


def preference_losses():
    """The same four losses as preference.sel, as numpy functions of W."""
    c, w, l = DATA["zoo_pc"], DATA["zoo_pw"], DATA["zoo_pl"]
    lp0 = logprobs(W0)
    b, tau, bs, gam, lam = 0.3, 0.3, 2.0, 1.0, 1.0
    lsig = lambda x: -np.logaddexp(0.0, -x)

    def dpo(W):
        lp = logprobs(W)
        return -np.mean(lsig(b * ((lp - lp0)[c, w] - (lp - lp0)[c, l])))

    def ipo(W):
        lp = logprobs(W)
        return np.mean(((lp - lp0)[c, w] - (lp - lp0)[c, l] - 1 / (2 * tau)) ** 2)

    def simpo(W):
        lp = logprobs(W)
        return -np.mean(lsig(bs * (lp[c, w] - lp[c, l]) - gam))

    def orpo(W):
        lp = logprobs(W)
        lo = lp - np.log(1 - np.exp(lp) + 1e-9)
        return -np.mean(lp[c, w] + lam * lsig(lo[c, w] - lo[c, l]))

    return dict(dpo=dpo, ipo=ipo, simpo=simpo, orpo=orpo)


def main():
    rows = [("reference W0", reward_of(W0), 0.0, "")]
    losses = preference_losses()
    shape = (DATA["zoo_C"], DATA["zoo_K"])

    pref = sel.load(HERE / "preference.sel", DATA)
    for name in ("dpo", "ipo", "simpo", "orpo"):
        W = np.asarray(pref.run(name)["W"])
        ref = so.minimize(lambda x: losses[name](x.reshape(shape)),
                          np.zeros(np.prod(shape)), method="L-BFGS-B",
                          options={"maxiter": 2000})
        gap = losses[name](W) - ref.fun
        assert gap < 1e-4, f"{name}: SEL loss differs from scipy by {gap:.2e}"
        rows.append((name, reward_of(W), kl_of(W), f"loss = scipy to {abs(gap):.0e}"))
        print(f"{name:7s} reward {rows[-1][1]:.3f}, KL {rows[-1][2]:.2f}  ({rows[-1][3]})")

    pg = sel.load(HERE / "policy_gradient.sel", DATA)
    Worc = np.asarray(pg.run("oracle")["W"])
    rows.append(("oracle (exact)", reward_of(Worc), kl_of(Worc), ""))
    curves = {}
    for tag, label in (("RF", "REINFORCE"), ("LO", "RLOO"), ("GR", "GRPO"), ("DR", "Dr. GRPO")):
        curves[label] = np.asarray(pg.eval(f"curve{tag}"))
        Wfin = np.asarray(pg.eval(f"th{tag}"))[-1]
        rows.append((label, reward_of(Wfin), kl_of(Wfin), ""))
        print(f"{label:9s} reward {rows[-1][1]:.3f}, KL {rows[-1][2]:.2f}")

    print("\n" + "=" * 56)
    print(f"{'method':<16} {'E[reward]':>10} {'KL to ref':>10}")
    for name, rew, kl, _ in sorted(rows, key=lambda t: -t[1]):
        print(f"{name:<16} {rew:>10.3f} {kl:>10.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("matplotlib not installed; skipping the picture")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160)
    marks = {"reference W0": ("*", "0.3", 16), "oracle (exact)": ("D", "black", 9)}
    nudge = {"REINFORCE": (16, 9), "oracle (exact)": (16, -5), "dpo": (16, -19)}
    for name, rew, kl, _ in rows:
        m, col, ms = marks.get(name, ("o" if name in ("dpo", "ipo", "simpo", "orpo")
                                      else "s", None, 9))
        ax.plot([kl], [rew], m, ms=ms, color=col, zorder=3)
        ax.annotate(name, (kl, rew), textcoords="offset points",
                    xytext=nudge.get(name, (8, -3)), fontsize=9)
    ax.set_xlabel("KL(policy, reference)")
    ax.set_ylabel("expected true reward")
    ax.set_title("Nine post-training methods, one testbed, one frontier")
    ax.grid(alpha=0.25)
    ax.set_xlim(right=2.15)       # room for the labels of the crowded top-right cluster
    for label, curve in curves.items():
        ax2.plot(range(len(curve)), curve, lw=2, label=label)
    ax2.axhline(reward_of(Worc), color="black", ls="--", lw=1, label="oracle (exact)")
    ax2.axhline(reward_of(W0), color="0.5", ls=":", lw=1, label="reference W0")
    ax2.set_xlabel("policy iteration")
    ax2.set_ylabel("expected true reward")
    ax2.set_title("Sampled policy-gradient methods (G = 16)")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "zoo.png")
    print(f"\nwrote {HERE / 'zoo.png'}")


if __name__ == "__main__":
    main()
