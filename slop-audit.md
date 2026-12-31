# Code-quality audit of 15 public repositories

Read-only audit. Other repositories were cloned with `git clone --depth 1` into `/tmp/audit-repos`. Nothing was pushed to those repositories. This file is the only change in `tjamescouch/sel`.

Bar used here: a claim about behavior is backed by a file:line citation and, where a command was run, the raw output. Anything not run is marked **UNVERIFIED**.

Date of the runs: 31 December 2026. Machine: Linux x86_64, 4 cores visible, no NVIDIA GPU, no Apple Metal, no FPGA board.

## Environment

```
Python 3.12.3
jax 0.12.2
numpy 2.6.0
scipy 1.18.1
pytest 9.2.0
Icarus Verilog version 12.0 (stable)     # Ubuntu apt, first owaveform run
Icarus Verilog version 13.0 (stable) (v13_0-dirty)  # built from tag v13_0 for the rerun
Yosys 0.33 (git sha1 2584903a060)
ngspice-42
z3 5.5.0   # Python package; system z3 --version printed Z3 version 4.8.12
node v22 / v24
google-chrome present
```

`numpy` on the machine started at 1.26.4 and was upgraded to 2.6.0 by the install used for these runs. CI pins were not reproduced one-for-one.

Commits audited:

| Repo | Commit |
|---|---|
| sel | `908c30c3eb7730779873b779b3c3e300050968e6` |
| sel2metal | `55f57909c3df9973e309ff9a9a31fc605daf6f70` |
| sel2rtl | `e6f534198a3e84486752d77d1938b870388608a2` |
| sellab | `574cbff440bb28650812ff9ece151570a249b4a9` |
| ocompute | `a4b2e405caa1d83427f6c7595edcec9bfa9edd39` |
| ofinance | `6c992422ac52e1128ef83d1c1a312e54379b7a40` |
| ologic | `74d50d8d05c5e6c6a38731702757fa68bea25707` |
| owaveform | `7547350de8276541ac34fbf5c7e149216dbd0102` |
| owavefront | `b28cbe3c60c355f9b4957f23468455a8e2bc01ea` |
| ospice | `562fa10649bc7a8d29bc1580f56d6ae40dc8e4fc` |
| omolecule | `8c7333c05c663cd95561da928e932c6c2f109f53` |
| orobotics | `4aca226a6577789ab3d8736533305f25df819215` |
| omnicompile | `8344b5a156d6310eedb361d1c0cbd0f65044dfec` |
| oleaner | `a303c5e8bcc7e8b5e2d727d0ec637aae9c55d90a` |
| owl | `7d043fba48a738b532bed63e4d4076ab26c2468a` |

## Scoring rubric

Per repo, 0–100:

- correctness / numerical stability: 40
- tests and verification: 25
- cross-backend consistency: 15. If the repo has no second implementation of the same math, this part is N/A and the other three are reweighted by 100/85.
- maintainability: 20

LOC used for the overall score is committed source in `.py .sel .cpp .hpp .mm .mjs .js .ts .tsx .jsx .v .vh .wgsl .c .h .cc .lean`, excluding `.git`, `node_modules`, `vendor`, `out`, and `build`. Generated kernels that are committed (`src/_stochastic_gen.py` and similar) are included. Markdown, JSON fixtures, VCD, and images are excluded.

## Summary

| Repo | Score | C/40 | T/25 | X/15 | M/20 | LOC | Tests | Top issue |
|---|---:|---:|---:|---:|---:|---:|---|---|
| sel | 81 | 34 | 17 | 13 | 17 | 54686 | gate incomplete: 2118 collected; shards still running | gate not finished on this VM |
| sel2metal | 75 | 33 | 18 | 12 | 12 | 54272 | portable-check passed: 107/110 conformance, 33/34 adversarial, certfuzz ok 88 / refused 112 | `tests/conformance.cpp` does not compile with clang++ and libstdc++ 14 |
| sel2rtl | 72 | 31 | 16 | 12 | 13 | 30795 | tools/cli/review/closed passed; `check_compiler.py` failed | z3 proof returned timeout |
| sellab | 66 | 30 | 12 | 10 | 14 | 23489 | unfinished; 539 collected; at least one `F` | suite did not finish |
| ocompute | 66 | 28 | 16 | 8 | 14 | 21008 | 762 passed, 4 failed, 39 skipped | 4 test failures, mixed real and missing Apple/Metal |
| ofinance | 65 | 29 | 13 | 11 | 12 | 27936 | unfinished; browser setup timed out | truncated `pi_` / `root2` in the `.sel` source |
| ologic | 73 | 32 | 16 | 10 | 15 | 4431 | engine 115 pass, 1 fail, 40 skip; browser 1 pass, 2 fail | WebGPU Chrome timed out; WGSL compile budget |
| owaveform | 79 | 34 | 18 | 13 | 14 | 84695 | with Icarus 13: 1291 passed, 1 failed, 21 skipped; boot suite hook timeout | speed budget 3492 ms > 2500 ms CI budget |
| owavefront | 68 | 32 | 12 | 8 | 16 | 4145 | full suite unfinished after >70 min; 5 short tests passed | full accuracy suite did not finish here |
| ospice | 54 | 16 | 18 | 8 | 12 | 45685 | 792 passed, 15 failed, 4 skipped | MOSFET flicker noise disagrees with ngspice by ~10^3 |
| omolecule | 78 | 33 | 20 | 12 | 13 | 19516 | 43 passed, 1 skipped | WGSL is float32; GPU path not executed here |
| orobotics | 72 | 31 | 19 | 10 | 12 | 16976 | 19 passed | `live.py --check` without sel2metal only checks a source hash |
| omnicompile | 76 | 32 | 18 | 11 | 15 | 3786 | first run 111 ok / 24 skip; with current compilers 1 fail, 1 skip | real-compiler test failed against current HEADs |
| oleaner | 76 | 32 | 18 | N/A reweighted | 15 | 9637 | 76 passed, 2 skipped | Lean not installed, so kernel checks skipped |
| owl | 64 | 28 | 12 | N/A reweighted | 14 | 2735 | todo backend 7 passed; frontend 4 passed | spec linter is tagged not-implemented; CI does not test the spec language |

**Overall score, weighted by the LOC column: 72.2 / 100.** LOC total 403792.

## Cross-repo issue list

Severity is about user-visible wrong numbers or a broken check, not style.

### 1. High — ospice MOSFET flicker noise disagrees with ngspice by about three orders of magnitude

Effort: 8–16 hours. Hardware: ordinary CPU. Needs `ngspice`.

`tests/test_flicker.py:1` says the comparison is “to 1e-6”. `tests/test_flicker.py:38-42` asserts `ratio < 1.0`.

Command: `python3 -m pytest -q --tb=line` in the ospice clone.

Raw output:

```
E   AssertionError: .noise inoise[25] ospice=1.30841909e-08 ngspice=1.43617532e-05 err=1.43e-05
    assert 999088.9558740422 < 1.0
/tmp/audit-repos/ospice/tests/test_flicker.py:42: AssertionError: .noise inoise[25] ospice=1.30841909e-08 ngspice=1.43617532e-05 err=1.43e-05
...
FAILED tests/test_flicker.py::test_flicker_noise_matches_ngspice[nmos, default-python]
FAILED tests/test_flicker.py::test_flicker_noise_matches_ngspice[nmos, default-browser]
...
15 failed, 792 passed, 4 skipped in 3168.85s (0:52:48)
```

Python and browser engines fail the same cases, so this is not a one-backend typo. ngspice on this machine is version 42. Whether CI’s ngspice matches 42 is **UNVERIFIED**.

### 2. High — ofinance Milstein step overshoots on a large negative shock

Effort: 4–8 hours. Hardware: ordinary CPU.

`sel/stochastic.sel:48-49`:

```
gbm_mil_step(S, r, q, sigma, dt, z) =
  S + gbm_mu(S, r, q) * dt + gbm_sig(S, sigma) * sqrt(dt) * z + gbm_mil(S, sigma) * dt * (z * z - 1.0)
```

Command output from the generated kernel `src/_stochastic_gen.py`:

```
gbm_mil_step S=100 r=0.05 q=0 sigma=0.8 dt=0.25 z=-8
(np.float64(285.25), np.float64(2.852500000000001), 25.0, -25.0, np.float64(860.0), np.float64(1381.0))
gbm_step same (np.float64(3.810156201198382), ...)
```

The exact log-step stays positive. The Milstein step sends the price from 100 to 285 on a large downward normal draw. Whether the shipped Monte Carlo uses this step at `dt=0.25` is **UNVERIFIED**; the kernel itself does this.

### 3. High — ofinance `.sel` constants are truncated; generated kernels restore full float64

Effort: 1–2 hours. Hardware: ordinary CPU.

`sel/stochastic.sel:7-11`:

```
pi_ = 3.14159
root2 = 1.41421
ncdf(x) = 0.5 * (1.0 + erf(x / root2))
```

`src/live.py:131-133` restores `math.pi` and `math.sqrt(2)` when lowering.

Command output:

```
trunc 10.450602476673346
full  10.450583572185565
sel   10.450602476673346
diff sel-full 1.8904487781412627e-05
kernel bs_pv 10.450583572185565
```

Evaluating `sel/stochastic.sel` in the sel interpreter prices the ATM call 1.89e-5 away from the committed kernel. JS and Python kernels matched each other exactly on the probes below.

### 4. Medium — sel2metal `tests/conformance.cpp` does not compile with clang++ and libstdc++ 14

Effort: 1–2 hours. Hardware: ordinary CPU.

`Makefile:1` sets `CXX := clang++`. `tests/conformance.cpp:49-55` stores `std::vector<std::pair<std::string, Json>>` inside `Json`.

```
clang++ -std=c++20 -O2 -Isrc -DSEL2METAL_PORTABLE -Iportable -c tests/conformance.cpp -o /tmp/conf-clang.o
...
error: static assertion failed due to requirement 'std::__is_complete_or_unbounded(...)'
error: arithmetic on a pointer to an incomplete type 'std::pair<std::basic_string<char>, (anonymous namespace)::Json>'
CLANG_EXIT:1
```

The same file compiled with `g++` (`EXIT:0`). The portable check in this audit was therefore run with `CXX=g++`. Whether Ubuntu CI’s `clang++` hits this is **UNVERIFIED**.

### 5. Medium — ospice committed buck Verilog disagrees with the sel2rtl 0.5.4 emitter on this checkout

Effort: 1–2 hours. Hardware: ordinary CPU.

`tests/test_digital.py:145-146` requires `buck.deck(BUCK, buck.verilog()) == BUCK`. `src/buck.py:25-30` rebuilds Verilog with the installed sel2rtl.

```
E   AssertionError: assert '* Digital bu...rilog\n.end\n' == '* Digital bu...rilog\n.end\n'
      -   output reg signed [15:0] r_soc,
      +   output signed [15:0] r_soc,
FAILED tests/test_digital.py::test_the_deck_holds_what_sel2rtl_makes_of_the_sel_file
```

Installed package version printed `0.5.4`, from the local sel2rtl clone. CI installs `sel2rtl==0.5.4` from the pin in `requirements.txt:6`. Whether the PyPI wheel emits the same text as this clone is **UNVERIFIED**.

### 6. Medium — owaveform timing and boot checks fail on this VM

Effort: 2–6 hours. Hardware: ordinary CPU. The budgets may be tight for a 4-core x86 VM; the failures were reproduced in isolation.

`packages/project/test/speed-budget.test.ts:8` uses 2500 ms when `CI` is set, else 1000 ms.

Isolated rerun:

```
CI=1 pnpm exec vitest run packages/project/test/speed-budget.test.ts
AssertionError: expected 3491.8704560000006 to be less than or equal to 2500
```

`packages/app/test/boot.test.ts:9-14` loads `main.js` in `beforeAll`. Isolated rerun:

```
FAIL |app|  test/boot.test.ts
Error: Hook timed out in 10000ms.
Tests  19 skipped (19)
```

### 7. Medium — ocompute tests fail on this Linux VM

Effort: 4–10 hours. Hardware: ordinary CPU for three of the four; VideoToolbox needs a Mac.

Full suite:

```
4 failed, 762 passed, 39 skipped, 3 warnings in 2280.79s (0:38:00)
FAILED tests/test_faults.py::test_the_readme_tells_the_truth
FAILED tests/test_jobs.py::test_mcp_today - KeyError: 'trust'
FAILED tests/test_media_transcode.py::VideoDropTests::test_parallel_videotoolbox_gop_transcode_and_http_drop
FAILED tests/test_menagerie.py::test_menagerie_end_to_end_markdown_report
```

Details:

- README snippet (`README.md:22-24`) calls `f.on("metal")` on a 512×512 GF product. The test `tests/test_faults.py:499-508` times out after 100 s. A 64×64 metal request on this machine fell back and returned:

```
calling metal
returned 6.876758575439453 uint32[64]  trust: UNVERIFIED
    note: asked for metal, ran elsewhere: metal: MLX is not usable: No module named 'mlx'
```

  The 512×512 README command itself did not finish in 30 s here. Whether that is a hang or load is **UNVERIFIED**.

- `tests/test_jobs.py:413` expects `r["trust"]`. A direct MCP `submit_job(..., verify=True)` returned:

```
{
  "id": "job-d1a676e70bdb61bfff31952eb9ab6587",
  "state": "running",
  ...
  "next": "not finished yet: ask job_status, then job_result, with this id"
}
```

  `src/ocompute/mcp.py:39` says submit waits up to `wait_s`, default 20. The job was still running, so `trust` was absent. Load on this VM is a plausible cause. **UNVERIFIED** on an idle machine.

- VideoToolbox: `Unknown encoder 'h264_videotoolbox'`. Missing Apple toolchain, and the test does not skip.

- Menagerie: `tests/test_menagerie.py:213` requires `report.count("`AGREE`") >= 12`. On this machine Metal is N/A, and the captured report counted 9. The test assumes Metal results.

README.md:51-56 already says CUDA, the FPGA board, LAN, cluster-across-network, and cloud have not been run on real hardware. Those remain unchecked here.

### 8. Medium — sel2rtl compiler check failed because a z3 proof timed out

Effort: 2–4 hours. Hardware: ordinary CPU.

`src/sel2rtl/formal.py:49` sets `Z3_TIMEOUT_MS = 10000`. `src/check_compiler.py:2892` requires status `proved`.

```
File "/tmp/audit-repos/sel2rtl/src/check_compiler.py", line 2892, in narrow_wires
    tools.proof(equiv.prove_emitter("probe", emit(d), d), "proved")
AssertionError: {'name': 'probe', 'status': 'unknown', 'verdict': 'timeout'}
COMPILER:1
```

Other checks in the same run:

```
TOOLS:0
CLI:0
REVIEW:0
CLOSED:0
```

Whether the timeout is load or a proof that no longer finishes in 10 s is **UNVERIFIED**.

### 9. Low — sel2metal refuses `logdet` and `sort`, which sel’s language surface includes

Effort: 4–12 hours. Hardware: ordinary CPU.

`sel/LANGUAGE.json` lists `logdet` and `sort`. `sel2metal/tests/conformance_gaps.txt:4-5`:

```
values/logdet | refuses | no logdet builtin
values/sort | refuses | no sort builtin
```

Portable check output:

```
refuses  values/logdet: refused: unknown name 'logdet'
refuses  values/sort: refused: unknown name 'sort'
conformance (language 3, /agent/repos/sel/conformance/suite.json): 110 cases, 107 pass, 3 known gaps, 0 wrong
```

This is a recorded gap, not a silent wrong answer.

### 10. Low — owl’s linter is specified and tagged not-implemented; CI tests only the todo example

Effort: 4–8 hours. Hardware: ordinary CPU.

`owl/components/linter.md:12-19` tags the lint CLI `[not-implemented: ...]`. `.github/workflows/test.yml` runs only `examples/todo` backend and frontend tests. Those passed: backend 7, frontend 4.

### 11. Low — Heston full-truncation step can produce a negative variance

Effort: 1–2 hours if a consumer forgets the positive-part rule. Hardware: ordinary CPU.

`sel/stochastic.sel:72-77` says `v` may go below zero and only the positive part is used.

```
heston_step ... dt=0.25 z=-3 zp=-3
...
returned v field index 6? -0.0033222750835880735
```

`heston_S` uses `max(v, 1e-12)` (`sel/stochastic.sel:73-74`). A caller that reads raw `v` can see a negative variance. Whether every engine applies the positive part is **UNVERIFIED**.

## Per-repo sections

### sel

Commit `908c30c3eb7730779873b779b3c3e300050968e6`.

What was run:

- Interpreter vs compiled JAX on a 40×5 least-squares problem. Raw output:

```
interp w [-0.6635352  -0.61341785 -1.6051494   0.7293494   0.80613936]
interp obj 3.703513420692165e-21 converged True grad 7.10149094974713e-10
compiled solve ({'w': Array([-0.6635352 , -0.61341785, -1.6051494 ,  0.7293494 ,  0.80613936], dtype=float64)}, {'method': 'lbfgs', 'iterations': 11, 'converged': True, 'grad_norm': 7.10149094974713e-10, 'objective': 3.703513420692165e-21, ...})
lstsq [-0.6635352  -0.61341785 -1.6051494   0.7293494   0.80613936]
```

- sel2metal CPU vs sel on `examples/ols.sel` from the sel2metal clone:

```
argmin w_ols: objective 0.143735 via newton (default)
  w = [1.38084, 1.95946]
w_ols (argmin):
  w = [2] [1.3808354, 1.9594595]
  witness: {objective: 0.143734643735, ... backend: "cpu-openblas-f64"}
```

- Gate collection: `2118/2123 tests collected (5 deselected)`. The serial gate run and the three shards did not finish on this VM. **UNVERIFIED:** full gate pass/fail counts. Nightly tests in `tests/nightly.txt` were not run.

Numerical notes from reading, not from a failing solve:

- `src/sel/solvers/methods.py:1017-1028` replaces a non-finite L-BFGS value with a large finite cliff so SciPy can backtrack.
- `src/sel/solvers/methods.py:1188-1189` maps a NaN derivative-free score to `inf`.
- `src/sel/solvers/methods.py:743-816` Newton checks non-finite gradients and has a 100-iteration default.
- `src/sel/solvers/solve.py:194-199` GDA runs the full step budget with no early stop. Convergence is judged afterwards (`solve.py:218`). That is a bounded budget, not an unbounded loop.
- Default grid search is `np.linspace(-10, 10, 81)` (`methods.py:1203`). A minimum outside that window is a real limitation. **UNVERIFIED** whether a shipped example hits it.
- `src/sel/values.py:77-78` records separate float32 and float64 tolerances. `tests/test_f32.py` exists; it was not finished in the gate run.

Maintainability: `src/sel/_prelude.py` is 2686 lines, `compiler.py` 2066, `evaluator.py` 1964. Large, but split by role.

Score: correctness 34/40, tests 17/25, cross-backend 13/15, maintainability 17/20. **81**.

### sel2metal

Commit `55f57909c3df9973e309ff9a9a31fc605daf6f70`.

Linux portable check, built with g++ because clang++ failed on `tests/conformance.cpp`:

```
conformance (...): 110 cases, 107 pass, 3 known gaps, 0 wrong
adversarial (...): 34 cases, 33 pass, 1 known gaps, 0 wrong
ok: 88
refused: 112
certfuzz: 200 lines written to build-portable/certfuzz.jsonl
EXIT:0
```

Not run, missing hardware or toolchain: Metal, CUDA execution, WebGPU/Dawn, `make test` C++ unit binary, naga WGSL compile. CUDA and Metal execution need those machines.

`src/solvers.cpp:69-72` copies sel’s gradient test and requires finite gradient and objective.

Maintainability: `src/lower.cpp` 8254 lines, `src/solvers.cpp` 5045, `tools/make_gallery.mm` 7905.

Score: 33/40, 18/25, 12/15, 12/20. **75**.

### sel2rtl

Commit `e6f534198a3e84486752d77d1938b870388608a2`.

```
TOOLS:0
COMPILER:1
CLI:0
REVIEW:0
CLOSED:0
```

The compiler failure is the z3 timeout quoted above. The rest of the local check scripts passed. Full CI also runs many `example_*.py` scripts against Icarus and owaveform; those full verify jobs were not run end to end. **UNVERIFIED:** full `verify.yml`.

Icarus 13 was built later. `check_compiler.py` had already failed under the earlier environment. A rerun of `check_compiler.py` with Icarus 13 was not done.

Score: 31/40, 16/25, 12/15, 13/20. **72**.

### sellab

Commit `574cbff440bb28650812ff9ece151570a249b4a9`.

`python3 -m pytest --collect-only -q` collected 539 tests. The suite was still running at audit write time. Progress showed at least one `F`. The failing test name was not printed yet because pytest `-q` prints tracebacks at the end. **UNVERIFIED:** pass/fail counts and the failing test.

Score is provisional: 30/40, 12/25, 10/15, 14/20. **66**.

### ocompute

Commit `a4b2e405caa1d83427f6c7595edcec9bfa9edd39`.

```
4 failed, 762 passed, 39 skipped, 3 warnings in 2280.79s (0:38:00)
```

See issue 7. CUDA execution was not possible: no NVIDIA GPU. README.md:53 says CUDA has never been run on an NVIDIA GPU. FPGA simulation ran in the menagerie report (`fpga-overlay-tier1 AGREE` on the Rule-110 case). A real board was not available.

Gray-Scott in the menagerie report uses explicit Euler (`u_next = u + dt * (...)`). The report printed `u in [0.2701, 1.0029]`. That is a small overshoot above 1. Whether the step is inside the stability limit for the chosen `dt` is **UNVERIFIED**.

Score: 28/40, 16/25, 8/15, 14/20. **66**.

### ofinance

Commit `6c992422ac52e1128ef83d1c1a312e54379b7a40`.

Verified:

- Generated Python vs JS kernels, max abs diff 0.0 on `gbm_step`, `bs_pv`, `cev_step`, `gbm_mil_step`.
- `bs_pv(100,100,1,0.05,0,0.2,1)` = `10.450583572185565`, matching the closed form that uses full `sqrt(2)`.
- Interpreter evaluation of the `.sel` file differs, issue 3.
- Milstein overshoot, issue 2.

Suite unfinished. Browser setup failed when rerun alone:

```
RuntimeError: timed out waiting for the deck to finish; status: computing
ERROR tests/test_browser.py::test_the_page_prices_its_first_deck_without_an_error
1 error in 108.95s
```

The full pytest log started with `EEEEEEEE`, matching eight browser setup errors. Whether those timeouts are load or a stuck page is **UNVERIFIED**. QuantLib was installed. The engine tests had not finished, so QuantLib agreement is **UNVERIFIED** in this audit.

Calibration uses bounded L-BFGS-B and three starts (`src/ofinance.py:1873-1900`). Heston calibration is a known non-unique inverse problem. The code keeps the best of three starts and does not claim a unique minimum. **UNVERIFIED:** a concrete false calibration on a shipped deck.

Score: 29/40, 13/25, 11/15, 12/20. **65**.

### ologic

Commit `74d50d8d05c5e6c6a38731702757fa68bea25707`.

Engine suite, including Icarus 12 for the first long run:

```
ℹ tests 156
ℹ pass 115
ℹ fail 1
ℹ skipped 40
✖ a preset recompiles to WGSL in under 50 ms
  AssertionError [ERR_ASSERTION]: Ising annealer 6×6 took 371.8 ms
```

`tests/engine.test.mjs:133` uses 200 ms when `CI` is set, else 50 ms. Isolated rerun without `CI`:

```
Ising annealer 6×6 took 193.8 ms
```

193.8 ms is under the 200 ms CI budget and over the 50 ms local budget. The isolated run did not set `CI`. **UNVERIFIED:** whether CI’s 200 ms budget passes on this VM.

40 skips include owaveform comparisons because `OLOGIC_OWAVEFORM` was unset.

Browser:

```
✔ the page works without WebGPU
✖ the page works on WebGPU
  Error: Chrome did not answer in 280 s
✖ WebGPU and the CPU give the same words
  Error: Chrome did not answer in 280 s
ℹ pass 1
ℹ fail 2
```

Software WebGPU was requested with `OLOGIC_SOFTWARE_GPU=1`. The CPU page path passed. WebGPU agreement is **UNVERIFIED**.

Score: 32/40, 16/25, 10/15, 15/20. **73**.

### owaveform

Commit `7547350de8276541ac34fbf5c7e149216dbd0102`.

First `pnpm test` used apt Icarus 12.0. The suite requires 13.0 (`tools/diffuzz/src/run.ts:33-44`). That run: 611 passed, 244 failed, 20 skipped. Those failures are a missing toolchain, not a simulator disagreement.

After building Icarus 13.0:

```
Test Files  2 failed | 113 passed (115)
Tests  1 failed | 1291 passed | 21 skipped (1313)
```

The remaining failures are the speed budget and the boot hook, issue 6. Icarus differential tests passed in that rerun.

Score: 34/40, 18/25, 13/15, 14/20. **79**.

### owavefront

Commit `b28cbe3c60c355f9b4957f23468455a8e2bc01ea`.

The time stepper is a spectral unitary split (`sel/schrodinger.sel:16-17`, `sel/setup.sel:13-24`), not an explicit Euler PDE step. `owave.py:29-36` refuses a grid coarser than 4.5 cells per packet wavelength.

The full pytest suite produced no output for more than 70 minutes while four worker processes stayed busy. CI timeout is 60 minutes. **UNVERIFIED:** full-suite pass/fail.

Short tests run separately:

```
python3 -m pytest -q --tb=line tests/test_accuracy.py::test_a_coarse_grid_is_refused_by_name tests/test_accuracy.py::test_shipped_grids_are_accepted
.....                                                                    [100%]
5 passed in 4.69s
```

WebGPU viewer vs SEL was not run.

Score: 32/40, 12/25, 8/15, 16/20. **68**. Tests are marked down because the suite that checks theory did not finish.

### ospice

Commit `562fa10649bc7a8d29bc1580f56d6ae40dc8e4fc`.

```
15 failed, 792 passed, 4 skipped in 3168.85s (0:52:48)
```

Issues 1 and 5. Diode law check:

```
sel diode_i_z(0.7) 0.005759597836589073
shockley 0.005759597836589073
```

`sel/devices.sel:8` continues the exponential along its tangent above `u = 80`. `lim_exp(100)` printed `1.163530700722637e+36` while `math.exp(100)` is `2.6881171418161356e+43`. That is intentional limiting, not a silent overflow.

Newton has a bounded iteration count and source stepping (`src/ospice.py:872-910`). `.optimize` uses L-BFGS-B with bounds and 8 starts (`src/optimize.py:29`, `src/optimize.py:285`). Non-unique circuit sizings are possible. **UNVERIFIED** on a shipped deck.

Score: 16/40, 18/25, 8/15, 12/20. **54**. Correctness is low because flicker noise is wrong against the stated oracle, on both engines.

### omolecule

Commit `8c7333c05c663cd95561da928e932c6c2f109f53`.

```
43 passed, 1 skipped in 3934.13s (1:05:34)
```

The skip reason was not printed by `-q`. `tests/test_pocket_and_workbench.py:399` skips when Chrome is missing; Chrome was present. The skip is therefore more likely the WebGPU adapter skip at line 576. **UNVERIFIED.**

```
python3 src/live.py --check
OK: 0 drift across sel/potentials.sel (b75fbc33bcd0) and all 9 JS / WGSL / Python kernel bundles.
```

Python vs JS `bond_eg` max abs diff `0.0`. Coincident atoms:

```
coincident py (np.float64(2461.759999993973), np.float64(-0.0), np.float64(-0.0), np.float64(-0.0))
```

`sel/potentials.sel:9` uses `1e-24` inside the square root, so a zero distance becomes `1e-12` rather than a division by zero. Forces at coincidence printed as signed zero.

WGSL kernels are `f32` (`viewer/potentials.wgsl.mjs:6`). They were not executed. Rounding the same inputs to float32 and evaluating the float64 kernel changed the result by `8.88e-07`. Actual WGSL arithmetic error is **UNVERIFIED**.

Score: 33/40, 20/25, 12/15, 13/20. **78**.

### orobotics

Commit `4aca226a6577789ab3d8736533305f25df819215`.

```
19 passed in 86.84s (0:01:26)
```

```
python3 src/live.py --check
live.py --check: all generated .sel kernels and RTL modules are up-to-date.
```

`src/live.py:874-889` only re-lowers through sel2metal if the binary is found. This run printed the hash-only success path. Byte-exact re-lowering was **not** done.

`sel/dynamics.sel:19` `splus(x, eps)` is a smooth stand-in for `max(x, 0)`. Command output:

```
splus(0, 1e-3) 0.0005 true max(0,0)=0
```

That bias is the documented smoothing. MPPI rollouts in `viewer/mppi.wgsl.mjs` are float32. Those GPU rollouts were not executed.

Score: 31/40, 19/25, 10/15, 12/20. **72**.

### omnicompile

Commit `8344b5a156d6310eedb361d1c0cbd0f65044dfec`.

Without compilers beside the repo:

```
Ran 111 tests in 8.562s
OK (skipped=24)
```

The 24 skips are `RealCompilers`, reason `no built compilers in /tmp/audit-repos`.

With current sel, sel2metal portable, and sel2rtl:

```
Ran 111 tests in 304.347s
FAILED (failures=1, skipped=1)
FAIL: test_a_complex_answer_is_not_a_real_one
AssertionError: 'the references disagree' not found in ['cpu refuses it, so only one reference answers']
skipped 'Metal GPU is unavailable: this build has no Metal backend (it was made with PORTABLE=1); use --backend cpu'
```

`.github/workflows/test.yml:33-35` pins older compiler commits. This audit used current HEADs. The failure is real for current HEADs. Agreement with the pinned CI commits is **UNVERIFIED**.

Score: 32/40, 18/25, 11/15, 15/20. **76**.

### oleaner

Commit `a303c5e8bcc7e8b5e2d727d0ec637aae9c55d90a`.

```
76 passed, 2 skipped in 248.01s (0:04:08)
SKIPPED [1] tests/test_gpgpu_ocompute.py:427: Real Lean 4 binary (~/.elan/bin/lean) not installed
SKIPPED [1] tests/test_navier_stokes_examples.py:30: lean not installed
```

The README is unusually explicit that the Navier–Stokes files are toy `List Nat` arithmetic and that the GPU path was slower than NumPy in the one rerun. Those README claims were not re-benchmarked here. **UNVERIFIED:** GPU timing.

Cross-backend score is N/A: the optional GPU prefilter is not a second required implementation of the annealer. Reweighted score **76**.

### owl

Commit `7d043fba48a738b532bed63e4d4076ab26c2468a`.

```
backend: 7 passed
frontend: 4 passed
```

Those tests exercise the todo example, not a spec checker. The linter is tagged not-implemented. Cross-backend is N/A. Reweighted score **64**.

## What could not be verified

- Full sel gate and nightly suites. 2118 gate tests were collected; the runs did not finish.
- sellab pass/fail counts. One failure was observed; the suite did not finish.
- ofinance engine/QuantLib results. Browser tests timed out.
- owavefront theory suite. Short grid checks passed.
- Metal, CUDA device execution, WebGPU numerical agreement, FPGA board, multi-machine cluster.
- sel2metal `make test` C++ unit tests, naga WGSL compile, WASM build.
- sel2rtl full `verify.yml` example matrix.
- omnicompile against the compiler commits pinned in its CI workflow.
- ologic WebGPU vs CPU words.
- omolecule WGSL float32 execution.
- Whether ospice CI’s ngspice and sel2rtl wheel match the versions used here.
- Lean kernel checks in oleaner.

## Hardware needed to close the unchecked items

Ordinary CPU CI can re-run the unfinished pytest suites, the ospice flicker comparison, the ofinance constant and Milstein checks, and the sel2metal clang compile.

Special hardware:

- Apple Metal: sel2metal CI, ocompute Metal, ofinance/ologic/omolecule/orobotics WebGPU is separate from Metal but Apple GPUs are the machines those READMEs cite.
- NVIDIA GPU: ocompute CUDA, sel2metal CUDA execution.
- FPGA board: ocompute board path. Simulation ran here.
- Multi-machine network: ocompute LAN/cluster claims.
- Browser WebGPU adapter: ologic, ofinance, omolecule, orobotics, owavefront viewer. This VM’s Chrome WebGPU path timed out for ologic.

No fix listed above requires a cluster except the ocompute multi-machine claims, which this audit did not treat as verified product behavior.
