#!/usr/bin/env python3
"""The surface of the language, as data: LANGUAGE.json.

The language is frozen. sel is implemented three times over (this
interpreter and compiler, sel2rtl's reader, and sel2metal's own parser and
solvers), so a new keyword, operator, builtin, prelude definition, solver or
`via` option has to be written three times, and until it is the three
disagree. This file lists everything of that kind, read out of the tables
the implementation itself uses, and tests/test_language_frozen.py fails when
the list no longer matches the committed LANGUAGE.json.

It does not freeze behaviour (the conformance suite does that) or the
implementation: a bug fix in the parser changes nothing here.

To change the language: get James's agreement, then in a pull request that
does nothing else, make the change, raise "language" by one and run

    python tools/language_surface.py --write

The other implementations follow in their own pull requests.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Raised by hand, by one, whenever anything below changes.
LANGUAGE = 1


def _prelude_definitions(text: str) -> dict:
    """Each prelude definition by the name it defines, with its source."""
    from sel.parser import parse
    from sel.printer import to_ascii
    out = {}
    for stmt in parse(text):
        name = getattr(stmt, "name", None)
        if name is None:
            raise SystemExit(f"prelude.sel: a statement with no name: {stmt!r}")
        out.setdefault(name, []).append(to_ascii([stmt]).strip())
    return {k: v[0] if len(v) == 1 else v for k, v in sorted(out.items())}


def surface() -> dict:
    from sel import builtins, config, data, lexer, nodes, parser
    from sel.solvers import plan

    env = builtins.make_builtins()
    node_fields = {
        name: [f.name for f in dataclasses.fields(cls)]
        for name, cls in sorted(vars(nodes).items())
        if dataclasses.is_dataclass(cls) and isinstance(cls, type)
        and cls.__module__ == nodes.__name__
    }
    return {
        "language": LANGUAGE,
        "lexer": {
            "keywords": sorted(lexer.KEYWORDS),
            "word_operators": dict(sorted(lexer.WORD_OPS.items())),
            "bracket_words": dict(sorted(lexer.BRACKET_WORDS.items())),
            "operators": sorted(lexer.MULTI_OPS) + sorted(lexer.SINGLE_OPS),
            "greek": sorted(lexer.GREEK),
            "unicode_operators": dict(sorted(lexer.UNICODE_OPS.items())),
            "unicode_words": {k: list(v) for k, v in sorted(lexer.UNICODE_WORDS.items())},
            "escapes": {k: list(v) for k, v in sorted(lexer.ESCAPES.items())},
            "continues_a_line": sorted(lexer.CONTINUATION_OPS) + sorted(lexer.CONTINUATION_KWS),
        },
        "grammar": {
            "binders": dict(sorted(parser.OP_BINDERS.items())),
            "keyword_binders": sorted(parser.KW_BINDERS),
            "binary_precedence": dict(sorted({**parser.BINARY, **parser.LOGIC}.items())),
            "non_associative": sorted(parser.NONASSOC),
            "right_associative": sorted(parser.RIGHT_ASSOC),
            "type_names": sorted(parser.TYPE_NAMES),
            "selection_kinds": sorted(nodes.SELECTION_KINDS),
            "nodes": node_fields,
        },
        "names": {
            "builtins": sorted(env.vars),
            "prelude": _prelude_definitions((ROOT / "src/sel/prelude.sel").read_text()),
        },
        "solving": {
            "solvers": sorted(plan.GRADIENT_METHODS | plan.FREE_METHODS | plan.ROOT_METHODS
                              | plan.EIGEN_METHODS | plan.SADDLE_METHODS),
            "via_options": sorted(plan.OPTIONS),
        },
        "config": {
            "settings": sorted(config.SETTINGS),
            "choices": {k: list(v) for k, v in sorted(config.CHOICES.items())},
        },
        "data": {
            "loaders": sorted(data.PATH_LOADERS),
            "functions": sorted(data.FUNCTIONS),
        },
    }


def render(s: dict) -> str:
    return json.dumps(s, indent=1, ensure_ascii=False, sort_keys=False) + "\n"


def differences(old, new, path="") -> list:
    """What changed between two surfaces, one line each, for the test's message."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            p = f"{path}.{k}" if path else str(k)
            if k not in old:
                out.append(f"added {p}: {json.dumps(new[k], ensure_ascii=False)}")
            elif k not in new:
                out.append(f"removed {p}")
            else:
                out += differences(old[k], new[k], p)
        return out
    if isinstance(old, list) and isinstance(new, list) and old != new:
        try:
            gone = [x for x in old if x not in new]
            came = [x for x in new if x not in old]
        except TypeError:
            gone = came = None
        if gone or came:
            return ([f"added to {path}: {json.dumps(x, ensure_ascii=False)}" for x in came]
                    + [f"removed from {path}: {json.dumps(x, ensure_ascii=False)}" for x in gone])
        return [f"reordered {path}"]
    if old != new:
        return [f"changed {path}: {json.dumps(old, ensure_ascii=False)} -> "
                f"{json.dumps(new, ensure_ascii=False)}"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rewrite LANGUAGE.json")
    args = ap.parse_args()
    text = render(surface())
    path = ROOT / "LANGUAGE.json"
    if args.write:
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
        return 0
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for line in differences(old, json.loads(text)):
            print(line)
        return 1
    print("LANGUAGE.json matches the implementation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
