# The conformance suite

sel is implemented three times: the interpreter and compiler in this
repository, [sel2rtl](https://github.com/tjamescouch/sel2rtl), which reads
programs through this one's parser and compiles a subset to fixed-point
Verilog, and [sel2metal](https://github.com/tjamescouch/sel2metal), which has
its own parser, printer, lowering and solvers in C++. This directory is what
the three agree on, as data.

- `cases/**/*.sel` — small programs. Each says in its comments what must be
  true of it: a value, a verdict, a refusal, a syntax error.
- `suite.json` — the same cases with their sources and the expected numbers,
  written by `tools/make_conformance.py`. This is the one file another
  implementation needs.
- `tests/test_conformance.py` runs every case in sel on every pull request and
  fails if sel no longer does what `suite.json` says;
  `tests/test_conformance_compiled.py` does the same through `sel compile
  --strict`, and lists the cases it refuses.

## What a case can say

```
-- tags: via root, function unknown
-- expect r converged
-- expect mid = 0.25 within 1e-9
-- expect far within 1e-6
-- expect r objective = 0 within 1e-12
-- expect bad refused
-- expect syntax error
```

| line | meaning |
|---|---|
| `NAME = V within TOL` | the definition `NAME` evaluates to `V` (a number or nested list). `V` is stated by the case's author from a closed form or an independent computation, and the tool will not write the suite unless sel agrees. |
| `NAME within TOL` | `NAME` evaluates to what sel gets. For answers with no closed form; `suite.json` marks them `"from": "sel"`. |
| `NAME converged`, `NAME not converged` | the verdict of the selection `NAME`. |
| `NAME objective = V within TOL` | the selection's objective at its answer. |
| `NAME refused` | solving or evaluating `NAME` is an error raised on purpose. A crash is not a refusal. The wording of the error is not compared. |
| `syntax error` | the program does not parse. |

`TOL` is absolute, element by element. A selection's value is its answer when
it has one unknown; cases with several unknowns expose them through ordinary
definitions or check the objective.

## What is not in it

- Anything random: `adam`, `sgd`, minibatches, `seeds`, sampled expectations.
  Draws differ between implementations by design.
- The wording of notes and errors.
- Performance.
- sel's gallery examples. They are long, and each implementation already runs
  them its own way.

## `suite.json`

```json
{"language": 1,
 "tolerance": "absolute: |got - value| <= atol, element by element",
 "cases": [{"id": "root/scalar", "tags": ["via root"], "source": "...",
            "checks": [{"kind": "converged", "name": "r", "value": true},
                       {"kind": "value", "name": "r", "shape": [], "atol": 1e-11,
                        "value": [0.7390851332151607], "from": "stated"}]}]}
```

`kind` is one of `value`, `objective`, `converged`, `refused`, `syntax_error`.
`value` is flat, row-major, with `shape` beside it. `language` is the number
in [LANGUAGE.json](../LANGUAGE.json).

## For an implementation that runs it

Run every case. For each, either every expectation holds, or the case is on a
list the implementation keeps of what it does not support, with the reason
and the name of its own refusal. A case that is on neither side (a wrong
value, a crash, an answer where a refusal was expected) is a bug. Lengthening
that list is a change to be reviewed on its own, like loosening any check.

## Adding a case

Write the `.sel` file under `cases/`, state the value from something other
than sel wherever you can, and run

    python tools/make_conformance.py --write

A case that needs new syntax is not a case: the language is frozen.
