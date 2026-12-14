"""Indented dump of a syntax tree, for the REPL and debugging."""
from __future__ import annotations

from dataclasses import fields, is_dataclass


def dump(node, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(node, list):
        return "\n".join(dump(n, indent) for n in node)
    if not is_dataclass(node):
        return pad + repr(node)

    simple, nested = [], []
    for f in fields(node):
        v = getattr(node, f.name)
        if v is None or v == () or v is False:
            continue
        if isinstance(v, (str, bool)):
            simple.append(f"{f.name}={v}" if f.name not in ("id", "text", "op", "kind", "name")
                          else str(v))
        else:
            nested.append((f.name, v))

    head = pad + type(node).__name__ + (" " + " ".join(simple) if simple else "")
    lines = [head]
    for fname, v in nested:
        items = v if isinstance(v, tuple) else (v,)
        if all(isinstance(x, str) for x in items):
            lines.append(pad + "  " + f"{fname}: " + ", ".join(items))
            continue
        if fname not in ("left", "right", "fn", "arg", "expr", "base", "body"):
            lines.append(pad + "  " + fname + ":")
            lines.extend(dump(x, indent + 2) for x in items)
        else:
            lines.extend(dump(x, indent + 1) for x in items)
    return "\n".join(lines)
