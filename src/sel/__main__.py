"""Command line and REPL.

    python -m sel                     interactive REPL
    python -m sel FILE                check a file, print it back in canonical ASCII
    python -m sel FILE --unicode      print it in Unicode
    python -m sel FILE --tree         print the syntax tree
    python -m sel run FILE... [NAME ...] [--data D.npz | --data k=v ...] [--via "adam(0.01, 500)"]
                                      solve selections (all of them if no NAME);
                                      several files concatenate into one program
    python -m sel compile FILE... [-o OUT.py] [--data D.npz | --data k=v ...] [--strict]
                                      generate standalone JAX code
    python -m sel config FILE [--write]
                                      extract a sidecar config (FILE.yaml) scaffold
                                      from the program's via lines
    python -m sel mutate FILE [--energy E | --ladder E1,E2 | --singles] [--diff]
                                      ablate a sel program by rewriting its syntax tree

In the REPL a line is submitted when it is complete; end it with an operator
or keyword (+, >>, st, where, ...) to continue on the next line. Commands:
:tree, :unicode, :ascii (toggle what is shown), :quit.
"""
from __future__ import annotations

import sys

from .lexer import LexError, _continues, lex_line
from .parser import ParseError, parse
from .printer import to_ascii, to_unicode
from .tree import dump


def continues(line: str) -> bool:
    """Does this REPL line need another line (ends in an operator or keyword)?"""
    toks = lex_line(line, 1)
    return bool(toks) and _continues(toks[-1])


def show(stmts, mode: set[str]) -> None:
    if "ascii" in mode:
        print(to_ascii(stmts))
    if "unicode" in mode:
        print(to_unicode(stmts))
    if "tree" in mode:
        print(dump(stmts))


def repl() -> None:
    mode = {"unicode"}
    print("Selection Calculus REPL. End a line with an operator to continue it; "
          ":tree :unicode :ascii toggle output; :quit exits.")
    buf: list[str] = []
    while True:
        try:
            line = input("... " if buf else ">>> ")
        except EOFError:
            print()
            return
        cmd = line.strip()
        if not buf and cmd.startswith(":"):
            if cmd in (":q", ":quit"):
                return
            flag = cmd[1:]
            if flag in ("tree", "unicode", "ascii"):
                mode ^= {flag}
                print("showing: " + (", ".join(sorted(mode)) or "nothing"))
            else:
                print(f"unknown command {cmd}")
            continue
        if cmd:
            buf.append(line)
            if continues(cmd):
                continue
        if not buf:
            continue
        src = "\n".join(buf)
        buf = []
        try:
            show(parse(src), mode)
        except (LexError, ParseError) as err:
            print(err)



def _data_arg(data: dict, arg: str) -> None:
    """One --data argument: an .npz path, or a k=v scalar (int if it looks
    like one, else float)."""
    import os

    import numpy as np

    if "=" in arg and not os.path.exists(arg):
        k, v = arg.split("=", 1)
        try:
            data[k] = int(v)
        except ValueError:
            data[k] = float(v)
        return
    with np.load(arg) as z:
        data.update({k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files})


def run(argv: list[str]) -> int:
    import numpy as np

    from .program import load
    from .values import SelError

    data, via, names, show_all = {}, None, [], False
    it = iter(argv)
    for a in it:
        if a == "--data":
            _data_arg(data, next(it))
        elif a == "--via":
            via = next(it)
        elif a == "--show-all":
            show_all = True
        else:
            names.append(a)
    if not names:
        print("usage: python -m sel run FILE [NAME ...] [--data D.npz | --data k=v] [--via STRATEGY] [--show-all]",
              file=sys.stderr)
        return 2
    import os

    # the first argument is always the program file; later arguments are
    # files only when they are spelled as one (.sel), so a selection that
    # happens to share a name with a file or directory still solves (F39)
    files = [names.pop(0)]
    while names and names[0].endswith(".sel"):
        files.append(names.pop(0))
    path = " ".join(files)
    # exists-and-not-dir, not isfile: a pipe (sel run /dev/stdin,
    # bash's <(...)) is a readable program too (F43)
    missing = [f for f in files if not os.path.exists(f) or os.path.isdir(f)]
    if missing:
        print(f"{path}: no such file: {', '.join(missing)}", file=sys.stderr)
        return 1
    try:
        prog = load(files, data)
        solved = list(names or prog.selections())
        for name in solved:
            print(prog.run(name, via=via))
        if show_all:
            show_bindings(prog, set(solved))
    except (LexError, ParseError, SelError) as err:
        print(f"{path}: {err}", file=sys.stderr)
        return 1
    return 0


def show_bindings(prog, skip: set) -> None:
    """Print every other top-level binding that evaluates to a tensor."""
    from . import nodes as N
    from .printer import to_ascii
    from .values import DataSet, Fn, SelError, Selection, Witness, _short

    seen = set()
    for s in prog.stmts:
        if not isinstance(s, N.Def) or s.params is not None or s.name in skip | seen:
            continue
        seen.add(s.name)
        try:
            v = prog.eval(s.name)
        except SelError as err:
            print(f"{s.name}: {err}")
            continue
        if isinstance(v, (Fn, DataSet, Selection, Witness, tuple)) or callable(v):
            continue
        print(f"{s.name} = {_short(v)}")
    for e in prog.exprs:
        try:
            print(f"{to_ascii(e)} = {_short(prog.eval(e))}")
        except SelError as err:
            print(f"{to_ascii(e)}: {err}")


def compile_cmd(argv: list[str]) -> int:
    import numpy as np

    from .compiler import CompileError, compile_file

    data, out, strict, files = {}, None, False, []
    it = iter(argv)
    for a in it:
        if a == "--data":
            _data_arg(data, next(it))
        elif a in ("-o", "--out"):
            out = next(it)
        elif a == "--strict":
            strict = True
        else:
            files.append(a)
    if not files:
        print("usage: python -m sel compile FILE... [-o OUT.py] [--data D.npz | --data k=v] [--strict]",
              file=sys.stderr)
        return 2
    try:
        code = compile_file(files, data, out=out, strict=strict)
    except (LexError, ParseError, CompileError) as err:
        print(f"{' '.join(files)}: {err}", file=sys.stderr)
        return 1
    if out is None:
        print(code)
    else:
        doc = code[: code.index('"""', 3) + 3]
        print(f"wrote {out}" + ("\n" + doc.split("\n", 2)[2].rstrip('"') if "Not compiled" in doc else ""))
    return 0


def config_cmd(argv: list[str]) -> int:
    """Extract a sidecar scaffold from a program's own via lines."""
    import os

    from .config import scaffold

    write = "--write" in argv
    files = [a for a in argv if not a.startswith("--")]
    if len(files) != 1:
        print("usage: python -m sel config FILE [--write]", file=sys.stderr)
        return 2
    with open(files[0], encoding="utf-8") as fh:
        src = fh.read()
    try:
        text = scaffold(os.path.basename(files[0]), parse(src))
    except (LexError, ParseError) as err:
        print(f"{files[0]}: {err}", file=sys.stderr)
        return 1
    if write:
        out = f"{files[0]}.yaml"
        if os.path.exists(out):
            print(f"{out} already exists; not overwriting it", file=sys.stderr)
            return 1
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {out}")
    else:
        print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "run":
        return run(argv[1:])
    if argv and argv[0] == "compile":
        return compile_cmd(argv[1:])
    if argv and argv[0] == "config":
        return config_cmd(argv[1:])
    if argv and argv[0] == "mutate":
        from .mutator import mutate_cmd
        return mutate_cmd(argv[1:])
    args = [a for a in argv if not a.startswith("--")]
    flags = {a[2:] for a in argv if a.startswith("--")}
    if not args:
        repl()
        return 0
    with open(args[0], encoding="utf-8") as fh:
        src = fh.read()
    try:
        stmts = parse(src)
    except (LexError, ParseError) as err:
        print(f"{args[0]}: {err}", file=sys.stderr)
        return 1
    show(stmts, flags & {"unicode", "tree"} or {"ascii"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
