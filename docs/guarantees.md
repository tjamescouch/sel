# Guarantees, Verification & Language Surface

Every runtime, numerical, and syntactic claim in `sel` is backed by automated tests in [`tests/`](../tests/) and shared cross-compiler suites.

---

## Runtime & Numerical Guarantees

- **Canonical syntax round-tripping:** `parse(print(t)) == t` holds across 10,000 fuzzed random ASTs per test run (two known shapes still lose parentheses; see [the frontend spec](../owl/components/frontend.md#invariants)), with ASCII as the canonical printed form (and lossless Unicode pretty-printing alongside it).
- **Independent mathematical referees:** Every gallery and runtime claim is tested against an independent implementation outside `sel` — `numpy.linalg.lstsq`, analytical closed forms, SciPy optimisers and special functions, adaptive `RK45` integrators, finite-difference stencils, or exact count models.
- **Interpreter / compiler equivalence:** `sel compile` matches interpreted `sel.Program` execution to machine precision, including seeded stochastic minibatches and reparameterised sampling.
- **Compiled constrained solves:** Constrained and bounded solves do not yet reach machine precision when compiled, because they finish by different steps. Most differ from the interpreter by under `1e-9`, but a compiled solve can stop in a different local minimum. It says `converged: True` only where it ruled out a saddle, and `None` where it could not. [The compiler spec](../owl/components/compiler.md) lists the known gaps.
- **Honest precision & witness certification:** Single-precision execution (`SEL_F32=1` or `dtype: f32`) declares single precision explicitly on its witness and skips the curvature check on unconstrained gradient-based solves, which are then never certified. Passing `certify: f64` re-evaluates the float32 solution once in float64 to judge gradient and curvature honestly without moving the iterate.
- **Bounded memory on large datasets:** Expectations over large datasets stream in bounded chunks with forward activations recomputed during the backward pass (`SEL_CHUNK` controls chunk size; `SEL_F32=1` switches execution to float32).

---

## Frozen Language Surface ([`LANGUAGE.json`](../LANGUAGE.json))

The SEL language surface is frozen at version 1.x:

- Every keyword, operator, builtin, prelude function, solver, and `via` strategy option is recorded in [`LANGUAGE.json`](../LANGUAGE.json), extracted directly from the implementation and gated by CI so accidental surface drift fails immediately.
- Because `sel` has three independent implementations (`sel`, [`sel2rtl`](https://github.com/tjamescouch/sel2rtl), and [`sel2metal`](https://github.com/tjamescouch/sel2metal)), any language addition is three coordinated additions; [`tools/language_surface.py`](../tools/language_surface.py) documents the process.

---

## Shared Cross-Compiler Suites

| Suite | Cases | Purpose |
| --- | ---: | --- |
| **[`conformance/`](../conformance/README.md)** | `108` | Self-contained programs pinning values (mostly from closed forms), convergence verdicts, named refusals, and syntax errors in `conformance/suite.json` — executed by `sel`, `sel2rtl`, and `sel2metal`. |
| **[`adversarial/`](../adversarial/README.md)** | `34` | Pathological optimization and root-finding traps (ill-conditioned valleys, saddle starts, flat quartics, non-isolated roots, unbounded objectives, redundant/infeasible constraints, `10^13` scale spreads) comparing solver verdicts side by side. |
