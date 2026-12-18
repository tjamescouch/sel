"""The slow pathway: a routing policy learned by GRPO from the model's
own prediction loss, with no gradient through the block choice and no
external reward.

Two timescales, alternating:
  FAST  adam trains the predictor (slowrl.sel) with routing held
        fixed -- the policy enters as a data matrix PI[L, K].
  SLOW  per round, the per-position loss field is measured with each
        block forced open on the frozen predictor; G whole routing
        tables are sampled from the policy, scored by that field, and
        the group-relative clipped surrogate updates the table logits.

    python examples/files/slowrl/run.py              # 8 rounds, ~3 min
    python examples/files/slowrl/run.py --rounds 4 --no-plot
"""
import pathlib
import subprocess
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
L, K, B = reference.L, reference.K, reference.B
G, EPS, LR_PI = 16, 0.2, 0.6


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def freeze(src, weights):
    """A 1-step, zero-lr solve warm-started at the trained weights
    publishes them unchanged, so ploss reads the frozen predictor."""
    return src.replace("fit via adam(0.01, 250) batch 32",
                       "fit via adam(0.0, 1) batch 32", 1)


def run(rounds=8, seed=0, lr_pi=LR_PI):
    if not (here / "duallag.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    src = (here / "slowrl.sel").read_text()
    rng = np.random.default_rng(seed)

    logits = np.zeros((L, K))
    adm = np.full((L, K), -1e9)             # inadmissible blocks masked out
    for i in range(L):
        for b in reference.admissible(i):
            adm[i, b] = 0.0
    valid = [i for i in range(L) if i >= 2 * B
             and reference.oracle_block(i) in reference.admissible(i)]

    weights, hist, t0 = None, [], time.time()
    for r in range(rounds):
        pi = softmax(logits + adm)

        # ---- FAST: train the predictor under the current policy
        p = sel.Program(src, data={"PI": pi}, base_dir=str(here), seed=seed + r)
        w = p.run("fit", start=weights)
        weights = {k: np.asarray(v) for k, v in w.values.items()}
        test = float(np.asarray(p.eval("loss")))

        # ---- the reward field: per-position loss, each block forced open
        lossmat = np.zeros((K, L))
        for b in range(K):
            one = np.zeros((L, K))
            one[:, b] = 1.0
            pb = sel.Program(freeze(src, weights), data={"PI": one},
                             base_dir=str(here), seed=seed)
            pb.run("fit", start=weights)
            lossmat[b] = np.asarray(pb.eval("ploss"), dtype=float)

        # ---- SLOW: GRPO on G sampled routing tables
        samples = np.stack([
            np.array([rng.choice(K, p=pi[i]) for i in range(L)])
            for _ in range(G)])
        R = np.array([-np.mean([lossmat[samples[g, i], i] for i in valid])
                      for g in range(G)])
        A = (R - R.mean()) / (R.std() + 1e-6)
        grad = np.zeros_like(logits)
        for g in range(G):
            for i in valid:
                onehot = np.zeros(K)
                onehot[samples[g, i]] = 1.0
                # one update per round: the ratio starts at 1, so the
                # clip is the formula's, not a binding constraint
                grad[i] += min(A[g], np.clip(1.0, 1 - EPS, 1 + EPS) * A[g]) \
                    * (onehot - pi[i])
        logits += lr_pi * grad / G

        po = float(np.mean([softmax(logits + adm)[i, reference.oracle_block(i)]
                            for i in valid]))
        hist.append({"test": test, "rstd": float(R.std()),
                     "rmean": float(R.mean()), "pi_oracle": po})
        print(f"round {r:>2}  test={test:.4f}  pi(oracle)={po:.3f}  "
              f"R: {R.mean():.4f}+-{R.std():.4f}  [{time.time() - t0:.0f} s]")
    return hist, softmax(logits + adm), weights, valid


def check(hist, pi, weights, valid, control=None):
    s = reference.encode((here / "duallag.txt").read_text())
    chance = np.log(4.0)
    oracle = reference.cond_entropy(s, reference.LAGS)
    print(f"chance {chance:.4f}   two-lag oracle {oracle:.4f}")

    # 1. the bootstrap: the reward field is FLAT until the fast pathway
    # makes routing consequential, then its spread explodes
    rstd = [h["rstd"] for h in hist]
    print(f"reward spread: round 0 {rstd[0]:.5f} -> max {max(rstd):.5f} "
          f"({max(rstd) / rstd[0]:.0f}x)")
    assert rstd[0] < 0.01
    assert max(rstd) > 25 * rstd[0]

    # 2. the pair escapes the plateau no single pathway could leave:
    # self-generated reward only, no gradient through the choice
    assert hist[0]["test"] > 1.3                  # starts at chance
    assert hist[-1]["test"] < 0.95                # ends past the plateau
    assert hist[-1]["test"] > oracle              # and leaks nothing

    # 3. what the RL actually buys -- measured against the frozen-
    # uniform control (F86): the LOSS falls either way, because the
    # soft routing table gives the right block 1/5 of the mass from
    # round 0 and the predictor can learn through the mixture. The
    # policy update's own, controlled effect is concentration: its
    # mass on the block holding the far source rises, the control's
    # cannot move at all.
    pio = [h["pi_oracle"] for h in hist]
    print(f"pi(oracle block): {pio[0]:.3f} -> {pio[-1]:.3f}")
    assert pio[-1] > pio[0] + 0.05
    if control is not None:
        cl = [h["test"] for h in control]
        print(f"frozen-uniform control: loss {cl[0]:.4f} -> {cl[-1]:.4f} "
              f"(falls too -- the mixture already learns); pi(oracle) "
              f"stays {control[0]['pi_oracle']:.3f}")
        assert cl[-1] < 0.95                       # the control also escapes
        assert abs(control[-1]["pi_oracle"] - control[0]["pi_oracle"]) < 1e-9
        assert pio[-1] > control[-1]["pi_oracle"] + 0.05

    # 4. the reward evaluations stand on a frozen predictor: a numpy
    # forward pass under a one-hot table matches the published model
    one = np.zeros((L, K))
    one[:, 2] = 1.0
    src = (here / "slowrl.sel").read_text()
    pb = sel.Program(src.replace("fit via adam(0.01, 250) batch 32",
                                 "fit via adam(0.0, 1) batch 32", 1),
                     data={"PI": one}, base_dir=str(here), seed=0)
    pb.run("fit", start=weights)
    idx = s[5000:5000 + L]
    gap = float(np.max(np.abs(
        reference.forward(weights, one, idx)
        - np.asarray(pb.fn("net")(np.asarray(idx, dtype=np.int32))))))
    print(f"numpy replica max |d logits| = {gap:.2e}")
    assert gap < 1e-9, gap


def draw(hist, pi, valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = np.arange(len(hist))
    test = [h["test"] for h in hist]
    rstd = [h["rstd"] for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=160)
    ax = axes[0]
    ax.plot(rounds, test, "o-", color="#1f77b4", label="held-out loss")
    ax.axhline(np.log(4.0), color="0.4", lw=1.0, ls=":")
    ax.text(len(hist) - 0.5, np.log(4.0) + 0.02, "chance", fontsize=8, ha="right")
    ax.axhline(0.3488, color="0.4", lw=1.0, ls="--")
    ax.text(len(hist) - 0.5, 0.3488 + 0.02, "two-lag oracle", fontsize=8, ha="right")
    ax2 = ax.twinx()
    ax2.plot(rounds, rstd, "s--", color="#d62728", ms=4, label="reward spread")
    ax2.set_ylabel("reward std over the group", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax.set_xlabel("round")
    ax.set_ylabel("held-out nats / char", color="#1f77b4")
    ax.set_title("the bootstrap: the reward field is flat until the fast\n"
                 "pathway makes routing consequential", fontsize=10)

    ax = axes[1]
    im = ax.imshow(pi.T, cmap="viridis", aspect="auto", origin="lower", vmin=0.0)
    oi = [i for i in valid]
    ax.plot(oi, [reference.oracle_block(i) for i in oi], "o", ms=5,
            mfc="none", mec="#ff6b6b", mew=1.6, label="block holding the far source")
    ax.set_xlabel("query position $i$")
    ax.set_ylabel("block $b$")
    ax.set_title("the policy after the last round", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    fig.suptitle("a routing policy learned from the model's own loss: "
                 "GRPO outside the program, adam inside", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = here / "slowrl.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    rounds = int(argv[argv.index("--rounds") + 1]) if "--rounds" in argv else 8
    hist, pi, weights, valid = run(rounds=rounds)
    control, *_ = run(rounds=rounds, lr_pi=0.0)
    check(hist, pi, weights, valid, control=control)
    if "--no-plot" not in argv:
        draw(hist, pi, valid)
