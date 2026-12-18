"""Run GRPO variants on the sparse-reward bandit and compare learning curves.

Each variant is a small edit to grpo.sel (or a change of one data value);
EDITS below is the whole diff for each.

    python examples/files/grpo/variants.py            # 8 seeds, writes curves.png and results.md
"""
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))

# Each variant replaces whole definitions of grpo.sel by name (Program.edit);
# EDITS below is the whole diff for each. A[g] is the advantage line inside
# surrogate's where block; clip-higher rewrites surrogate itself.
SURR = """surrogate(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + 0.28) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = r[c, s[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))"""
EXACT = """surrogate(W, Wo, c) = E[a ~ pi(Wo, c)] min(rho(a) A(a), clip(rho(a), 1 - e, 1 + e) A(a))
  where V      = E[a ~ pi(Wo, c)] r[c, a]
        sd     = sqrt(E[a ~ pi(Wo, c)] (r[c, a] - V)^2)
        A(a)   = (r[c, a] - V) / (sd + 1e-6)
        rho(a) = exp(logp(W, c, a) - logp(Wo, c, a))"""

# name -> (definitions to replace {name: new definition}, data overrides)
VARIANTS = {
    "GRPO": ({}, {}),
    "Dr. GRPO (no std)": ({"A": "A[g] = R[g] - mean(R)"}, {}),
    "clip-higher (DAPO)": ({"surrogate": SURR}, {}),
    "RLOO baseline": ({"A": "A[g] = R[g] - (G mean(R) - R[g]) / (G - 1)"}, {}),
    "no KL": ({}, {"b": 0.0}),
    "G = 16": ({}, {"G": 16}),
    "shrunk baseline": ({"A": "A[g] = R[g] - (G mean(R) + p0) / (G + 1)"}, {}),
    "exact (G -> inf)": ({"surrogate": EXACT}, {}),
    "shrunk baseline, no KL": ({"A": "A[g] = R[g] - (G mean(R) + p0) / (G + 1)"}, {"b": 0.0}),
    "Dr. GRPO, no KL": ({"A": "A[g] = R[g] - mean(R)"}, {"b": 0.0}),
}


SHARED = "--shared" in sys.argv
# A shared-parameter policy, closer to a language model: logits = F[c] . (W Y[a]) with one
# D x D matrix W for all prompts, instead of a separate row of logits per prompt.
POLICY_EDITS = {
    "pi": "pi(W, c) = %[a] -(F[c] . (W Y[a]))",
    "th": "th[k] = @+[W: [D, D]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)",
}


def make_task(C=32, K=16, G=8, D=8):
    r = np.random.default_rng(100)
    R = np.zeros((C, K))
    if SHARED:      # the right answer is the best under a hidden bilinear score, so it can be learned
        F, Y, Wt = r.normal(size=(C, D)), r.normal(size=(K, D)), r.normal(size=(D, D))
        R[np.arange(C), np.argmax(F @ Wt @ Y.T, axis=1)] = 1.0
        return dict(r=R, cs=np.arange(C), C=C, K=K, G=G, D=D, e=0.2, b=0.04, p0=0.5,
                    F=F, Y=Y, W0=np.zeros((D, D)))
    R[np.arange(C), r.integers(0, K, size=C)] = 1.0
    return dict(r=R, cs=np.arange(C), C=C, K=K, G=G, e=0.2, b=0.04, p0=0.5, W0=np.zeros((C, K)))


def program(edits):
    from sel import Program
    p = Program((HERE / "grpo.sel").read_text())
    if SHARED:
        p = p.edit(**POLICY_EDITS)
    return p.edit(**edits).source if edits else p.source


def run(args):
    name, seed = args
    from sel import Program
    edits, overrides = VARIANTS[name]
    data = {**make_task(), **overrides}
    t = time.time()
    curve = Program(program(edits), data=data, seed=seed).eval("curve")
    return name, seed, np.asarray(curve), time.time() - t


if __name__ == "__main__":
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    seeds = range(int(nums[0]) if nums else 8)
    tag = "_shared" if SHARED else ""
    jobs = [(name, s) for name in VARIANTS for s in seeds]
    with mp.get_context("spawn").Pool(2) as pool:
        results = pool.map(run, jobs)
    curves = {name: np.stack([c for n, _, c, _ in results if n == name]) for name in VARIANTS}
    secs = {name: np.mean([t for n, _, _, t in results if n == name]) for name in VARIANTS}

    rows = ["| Variant | Final reward (iter 40) | Mean over iterations | Reaches 0.5 at iter | s/run |",
            "| --- | --- | --- | --- | --- |"]
    n = len(seeds)
    for name, c in curves.items():
        final, auc = c[:, -1], c.mean(axis=1)
        hit = [int(np.argmax(row >= 0.5)) if (row >= 0.5).any() else None for row in c]
        hit_txt = f"{np.mean([h for h in hit if h is not None]):.1f}" if all(h is not None for h in hit) \
            else f"{sum(h is not None for h in hit)}/{n} runs"
        rows.append(f"| {name} | {final.mean():.3f} ± {final.std(ddof=1) / np.sqrt(n):.3f} | "
                    f"{auc.mean():.3f} ± {auc.std(ddof=1) / np.sqrt(n):.3f} | {hit_txt} | {secs[name]:.1f} |")
    table = "\n".join(rows)
    print(table)
    (HERE / f"results{tag}.md").write_text(f"{n} seeds per variant; ± is one standard error.\n\n" + table + "\n")
    np.savez(HERE / f"curves{tag}.npz", **{k.replace(" ", "_"): v for k, v in curves.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, c in curves.items():
        m, se = c.mean(0), c.std(0, ddof=1) / np.sqrt(n)
        ax.plot(m, label=name, lw=2 if name in ("GRPO", "shrunk baseline") else 1.2,
                ls="--" if "no KL" in name else "-")
        ax.fill_between(np.arange(len(m)), m - se, m + se, alpha=0.15)
    ax.set_xlabel("GRPO iteration")
    ax.set_ylabel("expected reward (exact)")
    policy = "shared bilinear policy" if SHARED else "tabular policy"
    ax.set_title(f"GRPO variants, sparse reward, {policy} (mean of {n} seeds)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / f"curves{tag}.png", dpi=130)
