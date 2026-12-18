"""The post-training testbed: a contextual bandit with graded rewards, an
imperfect SFT-ish reference policy, and Bradley-Terry preference pairs --
the standard RLHF data story, small enough to solve exactly.

  * graded rewards (1.0 / partial / 0), so KL penalties and clipping matter;
  * a reference policy W0 with reward-correlated but noisy logits, so
    staying close to it costs reward;
  * preference pairs drawn from W0's own behaviour, labelled by noisy
    Bradley-Terry on the true rewards.
"""
from pathlib import Path

import numpy as np

r = np.random.default_rng(0)
C, K, N = 16, 16, 4000

R = np.zeros((C, K))
for c in range(C):
    best, p1, p2 = r.choice(K, size=3, replace=False)
    R[c, best] = 1.0
    R[c, p1], R[c, p2] = r.uniform(0.3, 0.7, size=2)

W0 = 1.5 * (R + 0.35 * r.normal(size=(C, K)))
pi0 = np.exp(W0 - W0.max(1, keepdims=True))
pi0 /= pi0.sum(1, keepdims=True)

pc, pw, pl = [], [], []
while len(pc) < N:
    c = int(r.integers(0, C))
    a1, a2 = r.choice(K, size=2, replace=False, p=pi0[c])
    if R[c, a1] == R[c, a2]:
        continue
    p_win = 1.0 / (1.0 + np.exp(-(R[c, a1] - R[c, a2]) / 0.25))
    w, l = (a1, a2) if r.uniform() < p_win else (a2, a1)
    pc.append(c), pw.append(int(w)), pl.append(int(l))

path = Path(__file__).with_name("data.npz")
np.savez(path, zoo_r=R, zoo_W0=W0, zoo_cs=np.arange(C), zoo_C=C, zoo_K=K,
         zoo_pc=np.array(pc), zoo_pw=np.array(pw), zoo_pl=np.array(pl))
print(f"wrote {path}: {C} prompts x {K} answers, {N} preference pairs; "
      f"reference reward {float((pi0 * R).sum(1).mean()):.3f}, best possible 1.0")
