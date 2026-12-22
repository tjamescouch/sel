#!/usr/bin/env python3
"""The conformance suite: conformance/cases/**/*.sel -> conformance/suite.json.

Each case is a small sel program whose comments say what must be true of it:

    -- expect NAME = <number or nested list> within TOL
          NAME evaluates to this. The value is stated by whoever wrote the
          case (a closed form, an independent computation), and this tool
          refuses to write the suite unless sel agrees with it.
    -- expect NAME within TOL
          NAME evaluates to what sel gets. Use it only where there is no
          closed form; the suite marks the value as sel's own.
    -- expect NAME converged          the selection NAME reports converged
    -- expect NAME not converged      ... or reports that it did not
    -- expect NAME objective = V within TOL
    -- expect NAME objective within TOL
    -- expect NAME refused            solving or evaluating NAME is an error
                                      the implementation raises on purpose
    -- expect syntax error            the program does not parse
    -- tags: a, b                     what the case exercises

TOL is absolute: |got - want| <= TOL for every element. A case has at least
one expectation. Nothing here is stochastic: random draws differ between
implementations by design, so they are not conformance.

    python tools/make_conformance.py            check suite.json against sel
    python tools/make_conformance.py --write    rewrite suite.json

Another implementation reads suite.json alone: the source of each program is
in it. See conformance/README.md.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CASES = ROOT / "conformance" / "cases"
SUITE = ROOT / "conformance" / "suite.json"

NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
RULES = [
    ("syntax_error", re.compile(r"syntax error$")),
    ("refused", re.compile(r"(?P<name>\w+) refused$")),
    ("converged", re.compile(r"(?P<name>\w+) (?P<neg>not )?converged$")),
    ("objective", re.compile(rf"(?P<name>\w+) objective(?: = (?P<value>{NUM}))? within (?P<tol>{NUM})$")),
    ("value", re.compile(rf"(?P<name>\w+)(?: = (?P<value>.+?))? within (?P<tol>{NUM})$")),
]


class CaseError(Exception):
    pass


def read_case(path: pathlib.Path) -> dict:
    """A case file as its id, tags, source and the expectations written in it."""
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(CASES)
    case = {"id": rel.with_suffix("").as_posix(), "tags": [], "source": text, "checks": []}
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if line.startswith("-- tags:"):
            case["tags"] += [t.strip() for t in line[len("-- tags:"):].split(",") if t.strip()]
            continue
        if not line.startswith("-- expect "):
            continue
        body = line[len("-- expect "):].strip()
        for kind, rule in RULES:
            m = rule.match(body)
            if not m:
                continue
            d = m.groupdict()
            check = {"kind": kind}
            if d.get("name"):
                check["name"] = d["name"]
            if kind == "converged":
                check["value"] = not d["neg"]
            if kind in ("objective", "value"):
                check["atol"] = float(d["tol"])
                if d.get("value") is not None:
                    try:
                        check["stated"] = json.loads(d["value"])
                    except json.JSONDecodeError as e:
                        raise CaseError(f"{rel}:{n}: the value is not a number or a list: {e}")
            case["checks"].append(check)
            break
        else:
            raise CaseError(f"{rel}:{n}: not an expectation this tool knows: {body!r}")
    if not case["checks"]:
        raise CaseError(f"{rel}: no '-- expect' line")
    return case


def _flat(value):
    import numpy as np
    a = np.asarray(value, dtype=float)
    return list(a.shape), [float(v) for v in a.ravel()]


def _refusal(e: Exception) -> bool:
    """An error sel raises on purpose, as opposed to a crash."""
    import sel
    from sel.lexer import LexError
    from sel.parser import ParseError
    return isinstance(e, (sel.SelError, ParseError, LexError))


def measure(case: dict) -> dict:
    """Run a case in sel and return it with every expectation filled in.
    Raises CaseError where sel does not do what the case says."""
    import numpy as np
    import sel
    from sel.lexer import LexError
    from sel.parser import ParseError

    cid = case["id"]
    out = {k: case[k] for k in ("id", "tags", "source")}
    out["checks"] = []
    wants_syntax_error = any(c["kind"] == "syntax_error" for c in case["checks"])
    try:
        prog = sel.Program(case["source"])
    except (ParseError, LexError) as e:
        if wants_syntax_error and len(case["checks"]) == 1:
            out["checks"].append({"kind": "syntax_error"})
            return out
        raise CaseError(f"{cid}: does not parse: {e}")
    if wants_syntax_error:
        raise CaseError(f"{cid}: expected a syntax error, and it parses")

    witnesses = {}

    def witness(name):
        if name not in witnesses:
            witnesses[name] = prog.run(name)
        return witnesses[name]

    for c in case["checks"]:
        kind, name = c["kind"], c.get("name")
        if kind == "refused":
            try:
                if name in prog.selections():
                    witness(name)
                else:
                    prog.eval(name)
            except Exception as e:
                if not _refusal(e):
                    raise CaseError(f"{cid}: {name} crashed, which is not a refusal: "
                                    f"{type(e).__name__}: {e}")
                out["checks"].append({"kind": "refused", "name": name})
                continue
            raise CaseError(f"{cid}: {name} was expected to be refused, and it ran")
        if kind == "converged":
            got = bool(witness(name).converged)
            if got != c["value"]:
                raise CaseError(f"{cid}: {name} converged is {got}, expected {c['value']}: "
                                f"{witness(name).note}")
            out["checks"].append({"kind": "converged", "name": name, "value": got})
            continue
        if kind == "objective":
            shape, got = [], [float(witness(name).objective)]
        else:
            shape, got = _flat(prog.eval(name))
        if not all(np.isfinite(got)):
            raise CaseError(f"{cid}: {name} is not finite: {got}")
        check = {"kind": kind, "name": name, "shape": shape, "atol": c["atol"]}
        if "stated" in c:
            sshape, stated = _flat(c["stated"])
            if sshape != shape:
                raise CaseError(f"{cid}: {name} has shape {shape}, the case states {sshape}")
            worst = max((abs(a - b) for a, b in zip(got, stated)), default=0.0)
            if worst > c["atol"]:
                raise CaseError(f"{cid}: {name} is {got}, the case states {stated}: "
                                f"off by {worst:.3g}, more than {c['atol']:g}")
            check["value"], check["from"] = stated, "stated"
        else:
            check["value"], check["from"] = got, "sel"
        out["checks"].append(check)
    return out


def build() -> dict:
    import sel
    import importlib.util
    spec = importlib.util.spec_from_file_location("language_surface",
                                                  ROOT / "tools" / "language_surface.py")
    ls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ls)
    files = sorted(CASES.rglob("*.sel"))
    if not files:
        raise CaseError(f"no cases under {CASES}")
    return {
        "language": ls.LANGUAGE,
        "tolerance": "absolute: |got - value| <= atol, element by element",
        "cases": [measure(read_case(f)) for f in files],
    }


def compare(committed: dict, fresh: dict) -> list:
    """Where the committed suite and a fresh run disagree, one line each. A
    value sel recorded may move within its own tolerance; everything else
    must be equal."""
    out = []
    if committed.get("language") != fresh["language"]:
        out.append(f"language is {fresh['language']}, the suite says {committed.get('language')}")
    old = {c["id"]: c for c in committed.get("cases", [])}
    new = {c["id"]: c for c in fresh["cases"]}
    for cid in sorted(set(old) | set(new)):
        if cid not in old:
            out.append(f"{cid}: a case file that is not in suite.json")
            continue
        if cid not in new:
            out.append(f"{cid}: in suite.json, and its case file is gone")
            continue
        a, b = old[cid], new[cid]
        if a["source"] != b["source"] or a["tags"] != b["tags"]:
            out.append(f"{cid}: the case file changed since suite.json was written")
            continue
        if len(a["checks"]) != len(b["checks"]):
            out.append(f"{cid}: the number of expectations changed")
            continue
        for x, y in zip(a["checks"], b["checks"]):
            xv, yv = x.get("value"), y.get("value")
            if x.get("from") == "sel" and y.get("from") == "sel" and x["shape"] == y["shape"] \
                    and x["atol"] == y["atol"] and x["name"] == y["name"]:
                worst = max((abs(p - q) for p, q in zip(xv, yv)), default=0.0)
                if worst > x["atol"]:
                    out.append(f"{cid}: {x['name']} moved by {worst:.3g}, more than its "
                               f"tolerance {x['atol']:g}: sel's answer changed")
            elif x != y:
                out.append(f"{cid}: expectation differs: {json.dumps(x)} in suite.json, "
                           f"{json.dumps(y)} now")
    return out


def render(suite: dict) -> str:
    return json.dumps(suite, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="rewrite conformance/suite.json")
    args = ap.parse_args()
    try:
        fresh = build()
    except CaseError as e:
        print(e)
        return 1
    n = len(fresh["cases"])
    if args.write:
        SUITE.write_text(render(fresh), encoding="utf-8")
        print(f"wrote {SUITE.relative_to(ROOT)}: {n} cases, "
              f"{sum(len(c['checks']) for c in fresh['cases'])} expectations")
        return 0
    committed = json.loads(SUITE.read_text(encoding="utf-8")) if SUITE.exists() else {}
    problems = compare(committed, fresh)
    for p in problems:
        print(p)
    if not problems:
        print(f"conformance/suite.json holds: {n} cases")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
