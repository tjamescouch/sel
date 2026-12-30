# GRPO in SEL

`grpo.sel` is the whole algorithm: a softmax policy, the clipped surrogate on
a sampled group with normalised advantages, a KL penalty to the reference
policy, and the outer iteration in which each policy maximises the surrogate
built from the previous one:

```math
\theta_k=\arg\max_{W}\ \mathbb E_c\Big[\tfrac1G\sum_g\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1 \pm \epsilon)\,A_g\big)-\beta\,\mathrm{KL}\big(\pi_W(\cdot|c)\,\|\,\pi_{W_0}(\cdot|c)\big)\Big],\quad\rho_g=\tfrac{\pi_W(s_g|c)}{\pi_{\theta_{k-1}}(s_g|c)},\ A_g=\tfrac{R_g-\bar R}{\mathrm{std}(R)+10^{-6}}
```

```
th[k] = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0] = W0
th via adam(0.05, 4) iterations 40
```

The task is a sparse-reward contextual bandit: 32 prompts, 16 answers, one
correct (reward 1, else 0); with groups of 8, about 60% of groups start with
no correct answer. `curve[k]` is the exact expected reward of iterate k.

```
python examples/files/grpo/run.py             # about 30 s; writes grpo.png
```

<img src="grpo.png" width="900" alt="Left: GRPO learning curves over 40 policy iterations for three seeds. Right: the final policy heatmap -- a bright cell in most rows, on the one correct answer, and a few rows left flat">

The right panel is the sparse-reward story in one picture: most prompts have
locked onto their correct answer, and a few rows are still flat.

The flat rows are not prompts whose groups never contained the answer. A
group of 8 misses with probability about 0.6, so missing 40 times running has
probability about 1e-9. A flat row found its answer many times. In a round
whose group holds no reward the surrogate is zero for that prompt, the KL
penalty is the only term acting, and it pulls the policy back to the
reference. Near the start a step up is undone before the next one arrives.
A [sellab course lab](https://github.com/tjamescouch/sellab/blob/main/courses/learning-from-first-principles/lab03-grpo/README.md)
measures this on this program: one stuck prompt rises in 16 of the 40 rounds
and returns each time; with the penalty removed no probability ever falls and
every prompt is learned; with groups of 16 and the penalty kept, none is left
behind.

The surrogate is checked in `tests/test_runtime.py`: at W = W_old it is 0 and
its gradient equals the policy-gradient formula (1/G) sum A_g grad log pi(s_g)
to 1e-12.

## Variants

`variants.py` runs each variant for 8 seeds (`python variants.py 8`, add
`--shared` for the shared-parameter policy). Every variant is one edit:

| Variant | Edit |
| --- | --- |
| Dr. GRPO (no std) | `A[g] = R[g] - mean(R)` |
| clip-higher (DAPO) | `clip(rho[g], 1 - e, 1 + 0.28)` |
| RLOO baseline | `A[g] = R[g] - (G mean(R) - R[g]) / (G - 1)` |
| shrunk baseline | `A[g] = R[g] - (G mean(R) + p0) / (G + 1)` |
| no KL / G = 16 | data: `b = 0` / `G = 16` |
| exact (G -> inf) | the surrogate as an exact expectation over the old policy (5 lines) |
| shared policy | `pi(W, c) = %[a] -(F[c] . (W Y[a]))` and `@+[W: [D, D]]` |

## Results (8 seeds, mean over 40 iterations, ± one standard error)

| Variant | Tabular policy | Shared bilinear policy |
| --- | --- | --- |
| GRPO | 0.418 ± 0.007 | 0.736 ± 0.005 |
| Dr. GRPO (no std) | 0.381 ± 0.005 | 0.726 ± 0.005 |
| clip-higher (DAPO) | 0.453 ± 0.007 | 0.742 ± 0.003 |
| RLOO baseline | 0.388 ± 0.005 | 0.728 ± 0.004 |
| no KL | 0.673 ± 0.003 | 0.743 ± 0.006 |
| G = 16 | 0.646 ± 0.003 | 0.773 ± 0.004 |
| shrunk baseline | 0.512 ± 0.001 | 0.732 ± 0.005 |
| exact (G -> inf) | 0.813 | 0.826 |

![learning curves](grpo_variants.png)

## What this does and does not show

* With a tabular policy, every prompt has its own parameters and Adam rescales
  each parameter, so per-prompt advantage scaling cancels: GRPO and Dr. GRPO
  are identical without the KL term. The differences in the tabular column are
  mostly differences in effective KL strength. Use the shared policy for
  claims about normalisation.
* With shared parameters the algorithmic tweaks (std, clipping, RLOO,
  shrinkage, KL) move results by at most about two standard errors. What
  matters is variance: G = 16 helps clearly, and the exact-expectation oracle
  shows how much is left (0.826 vs 0.736). Variance reduction is the lever on
  this task.
* The shrunk baseline gives failures a negative advantage even when a whole
  group fails. It looked strong with the tabular policy (0.512 vs 0.418), but
  that gain mostly disappears without KL (0.677 vs 0.673) and with shared
  parameters. At the shared, untuned learning rate used here it is not an
  improvement; a per-method tuning sweep could still change that ranking.
* This is a toy bandit, not a language model. It is a fast place to test
  hypotheses before spending compute, not evidence about LLM training.
