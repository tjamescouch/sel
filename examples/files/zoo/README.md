# The post-training zoo

Nine post-training algorithms — DPO, IPO, SimPO, ORPO, REINFORCE, RLOO,
GRPO, Dr. GRPO, and an exact-expectation oracle — on one shared testbed, in
about a hundred lines of SEL across two files.

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\mathrm{sur}(W,\theta_{k-1},c)-\beta\,\mathrm{KL}\big(\pi_W(\cdot|c)\,\|\,\pi_{W_0}(\cdot|c)\big)\Big],\qquad\mathrm{sur}\in\{\mathrm{surRF},\ \mathrm{surLO},\ \mathrm{surGR},\ \mathrm{surDR}\}
```

```
python examples/files/zoo/run.py           # about 30 s; writes zoo.png
```

<img src="zoo.png" width="900" alt="Left: the reward-vs-KL frontier of nine post-training methods. Right: learning curves of the sampled policy-gradient methods against the exact oracle">


The testbed (`make_data.py`) is the RLHF data story at a size that can be
solved exactly: a 16-prompt x 16-answer bandit with graded rewards, an
imperfect SFT-ish reference policy, and 4,000 Bradley-Terry preference
pairs sampled from the reference's own behaviour.

**The one-line-edit thesis.** Each file holds one family, and the methods
differ only in one line:

* `preference.sel` — plain selections. DPO -> IPO swaps
  `lsig(b (...))` for `(... - 1/(2 tau))^2`; SimPO drops the reference from
  DPO's margin; ORPO swaps in a log-odds ratio.
* `policy_gradient.sel` — iterated selections (15 policy iterations, G = 16
  sampled answers per prompt). GRPO -> Dr. GRPO is deleting
  `/ (std(R) + 1e-6)` from the advantage line.

**Everything is checked.** Each preference method's solved loss is compared
against an independent scipy L-BFGS optimisation of the same loss (they
agree to 1e-5 or better), and the exact-expectation oracle bounds what any
sampled method can reach.

**The picture.** Plotted as expected true reward against KL from the
reference, eight of the nine methods land on a single monotone frontier —
on this testbed they differ mainly in how much KL they spend, not in
reaching different frontiers. The exception is SimPO, which sits below the
frontier (more KL than IPO for less reward: its reference-free loss never
sees the KL it spends). DPO with ample Bradley-Terry data lands
essentially on the oracle; IPO's bounded margin makes it the most
KL-conservative, exactly as its derivation suggests.
