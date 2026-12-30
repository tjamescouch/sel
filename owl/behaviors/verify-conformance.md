# verify-conformance

enforces the frozen language surface (`LANGUAGE.json`) and checks numerical, verdict, refusal, and syntax parity across `conformance/suite.json` and `adversarial/suite.json`.

## flow

1. `python3 tools/language_surface.py` extracts keywords, operators, escapes, precedence rules, AST node schemas, builtins, prelude definitions, solvers, `via` options, sidecar keys, and data loaders from implementation tables and diffs them against `LANGUAGE.json`.
2. `pytest tests/test_conformance.py` runs all 108 cases in `conformance/suite.json`, checking elementwise `value` within `atol`, `objective`, `converged` verdict, expected `refused` errors, and `syntax_error` cases across both interpreted and compiled execution [partial: only the interpreter is run; compiled by hand, 81 of the 108 cases agree, 16 stop on a construct the compiler refuses by name, and 11 are accepted and then fail, counting as failures the 3 expected refusals that crash without naming the construct: `cyclic-definition`, `recurrence-without-a-base` and `calling-a-number`].
3. `pytest tests/test_adversarial.py` runs all 34 pathological optimization and root-finding cases in `adversarial/suite.json` and verifies every expected convergence or non-convergence verdict.
4. `pytest tests/test_cheatsheet.py` round-trips and runs every `CHEATSHEET.md` row and compares it with the number the mathematics gives, so documentation cannot drift from language semantics.

## failure modes

- unapproved addition, removal, or rename of any language token, node, builtin, prelude function, solver, or `via` option without bumping `LANGUAGE`: `tools/language_surface.py` and `tests/test_language_frozen.py` fail naming the diff path.
- an evaluated value exceeds `atol`, an expected refusal crashes or succeeds silently, or a solver claims `converged=True` on an unsolved adversarial trap: conformance or adversarial tests fail.
- `python3 tools/make_conformance.py --write` finds disagreement with an author-stated closed-form answer: refuses to overwrite `conformance/suite.json`.
