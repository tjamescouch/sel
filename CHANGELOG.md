# Changelog

## 1.0.0 — 2026-12-16

The language is frozen; 1.0.0 says so out loud. Programs that parse and
solve today will keep doing so: changes from here are additive (new
builtins, new solver chains, new examples) or diagnostic (better
warnings and witness notes), never semantic.

What stands behind the number:

- ~560 tests green on macOS and Linux, including the full example suite.
- 37 worked examples, each checked against an independent reference
  (closed forms, scipy/numpy reimplementations, classical algorithms),
  each drawing its picture from the solved program.
- Three rounds of external bug reports (SEL-1..SEL-24) closed, with the
  governing principle "equivalent programs must agree" enforced by test.
- Cross-platform convergence hardened: gauge freedoms fixed by
  construction rather than by AL equalities, platform-sensitive Newton
  basins routed through staged `lbfgs >> newton` solves, witness
  verdicts judged in the problem's own units.
- The last known silent-wrong-answer footgun retired: a derivative
  binder whose body spans `+`/`-` now warns (the whole sum is
  differentiated, which is almost never what the writer meant, and
  residuals written that way "converge" to constants). Parenthesize
  `('[x] f(x)) + ...` for a term, `'[x] (...)` for the sum.

## 0.9.0 and before

Prehistory: the language and solver stack grew alongside the example
gallery. See the git log.
