# verify-conformance

enforces the frozen language surface (`LANGUAGE.json`) and verifies numerical, verdict, refusal, and syntax parity across `conformance/suite.json` and `adversarial/suite.json`.

## flow

1. `python3 tools/language_surface.py` extracts every keyword, word/bracket/unicode operator, escape, precedence rule, AST node schema, builtin, prelude definition, solver, `via` option, sidecar config key, and data loader directly from implementation tables and diffs them against `LANGUAGE.json`.
2. `pytest tests/test_conformance.py` executes every case in `conformance/suite.json` (108 cases) and checks each `value` (within elementwise absolute `atol`), `objective`, `converged` verdict, intentional `refused` error, and `syntax_error`.
3. `pytest tests/test_adversarial.py` (or `python3 adversarial/run.py`) executes all 34 pathological optimization and root-finding stress programs in `adversarial/suite.json` and verifies every expected convergence or non-convergence verdict.
4. `python3 tools/make_cheatsheet.py` verifies every entry of `CHEATSHEET.md` against live runtime evaluation so documentation and implementation cannot drift.

## failure modes

- accidental addition, removal, or renaming of any keyword, operator, builtin, prelude function, solver, or `via` option without bumping `LANGUAGE` and regenerating `LANGUAGE.json`: `tools/language_surface.py` and `tests/test_language_frozen.py` fail naming the exact diff path.
- an implementation returns a value outside `atol`, crashes instead of raising a clean refusal, or claims `converged` on an unsolved adversarial trap: the conformance or adversarial test fails.
- regenerating `conformance/suite.json` (`python3 tools/make_conformance.py --write`) when `sel` disagrees with an author-stated closed-form value: the generator refuses to write `suite.json`.
