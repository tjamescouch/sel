"""The cheat sheet, generated from things that are checked.

    python tools/make_cheatsheet.py            # rewrite CHEATSHEET.md
    python tools/make_cheatsheet.py --typst D  # write D/sel-cheat-sheet.typ for the PDF
    python tools/make_cheatsheet.py --png      # redraw CHEATSHEET.png, the README's picture
                                               # (needs typst==0.15.2, as CI pins)

Every row is SEL, its mathematics, and a small instance with the number the
mathematics gives. tests/test_cheatsheet.py parses each row, round-trips it
through both printers, runs it, and compares: a row whose syntax or meaning
changes fails there. Solver and option names are read from the solver tables.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sel import parse, parse_expr  # noqa: E402
from sel import nodes as N  # noqa: E402
from sel.solvers import plan  # noqa: E402


@dataclass(frozen=True)
class Row:
    sel: str                    # an expression, or whole statements
    math: str                   # LaTeX, typeset in both outputs
    note: str
    expect: object              # what the row must evaluate to on `data`
    data: dict = field(default_factory=dict)
    setup: str = ""             # definitions the instance needs
    probe: str = ""             # what to evaluate, when not the row itself
    via: str = ""

    def is_statement(self) -> bool:
        # `z[i] = ...` would also parse as an equality, so ask for definitions first
        return all(isinstance(s, N.Def) for s in parse(self.sel))

    def tree(self):
        return parse(self.sel) if self.is_statement() else parse_expr(self.sel)


V = np.array([3.0, 1.0, 2.0])
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
Y = np.array([1.0, 3.0, 4.0])
W = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
Z = np.exp(-V / 0.5)
PAIR = {"f": "f(a) = (a - 2)^2\n"}

SECTIONS = [
    ("Selections", [
        Row("@ ||y - X ?w||^2", r"\arg\min_w \lVert y - Xw\rVert^2", "`?w` marks the unknown",
            np.linalg.lstsq(X, Y, rcond=None)[0], {"X": X, "y": Y}),
        Row("@[a: R] f(a)", r"\arg\min_{a\in\mathbb{R}} f(a)", "the unknown, with its type",
            2.0, setup=PAIR["f"]),
        Row("@+[a: R] g(a)", r"\arg\max_a g(a)", "argmax", 2.0, setup="g(a) = 5 - (a - 2)^2\n"),
        Row("@[l >= 3] f(l)", r"\arg\min_{l\ge 3} f(l)", "a bound", 3.0, setup=PAIR["f"]),
        Row("@[x] ||x - p||^2 st +[i] x[i] = 1, x >= 0",
            r"\arg\min_x \lVert x-p\rVert^2\ \text{s.t.}\ \textstyle\sum_i x_i = 1,\ x\ge 0",
            "`st` takes every comma after it", np.array([0.7, 0.3]),
            {"p": np.array([0.9, 0.5])}),
        Row("@[x: R] ^[y: R] x^2 + x y - y^2 + 3 y",
            r"\arg\min_x \max_y\ x^2 + xy - y^2 + 3y", "a game; `w[\"y\"]` is the other player",
            -0.6),
    ]),
    ("Binders", [
        Row("+[i] v[i]", r"\sum_i v_i", "sum; also `sum[i]`", V.sum(), {"v": V}),
        Row("*[i] v[i]", r"\prod_i v_i", "product; also `prod[i]`", V.prod(), {"v": V}),
        Row("_[i] v[i]", r"\min_i v_i", "min; also `min[i]`", V.min(), {"v": V}),
        Row("^[i] v[i]", r"\max_i v_i", "max; also `max[i]`", V.max(), {"v": V}),
        Row("lse[i] v[i]", r"\log \sum_i e^{v_i}", "log-sum-exp", np.log(np.exp(V).sum()), {"v": V}),
        Row("all[i] v[i] > 0", r"\forall i\ (v_i > 0)", "takes the comparison in", True, {"v": V}),
        Row("any[i] v[i] > 5", r"\exists i\ (v_i > 5)", "takes the comparison in", False, {"v": V}),
    ]),
    ("Calculus", [
        Row("'[a] f(a)", r"\nabla_a f(a)", "gradient, at the `a` in scope", 6.0,
            {"a": 5.0}, PAIR["f"]),
        Row("u'(2)", r"u'(2)", "derivative of a function", 12.0, setup="u(t) = t^3\n"),
        Row("int[t: 0..2] u(t)", r"\int_0^2 u(t)\,dt", "integral", 4.0, setup="u(t) = t^3\n"),
    ]),
    ("Probability", [
        Row("%[i; T] v[i]", r"e^{-v_i/T} \,/\, \textstyle\sum_j e^{-v_j/T}", "softmin: low cost, high weight",
            Z / Z.sum(), {"v": V, "T": 0.5}, probe="[q(0), q(1), q(2)]"),
        Row("softmax[i; T] v[i]", r"e^{v_i/T} \,/\, \textstyle\sum_j e^{v_j/T}", "prints as `%[i; T] -v[i]`",
            (1 / Z) / (1 / Z).sum(), {"v": V, "T": 0.5}, probe="[q(0), q(1), q(2)]"),
        Row("E[i ~ %[j; T] v[j]] v[i]", r"\mathbb{E}_{i\sim q}[v_i]", "an exact sum when discrete",
            (Z * V).sum() / Z.sum(), {"v": V, "T": 0.5}),
        Row("KL(N(0, 1), N(1, 2))", r"D_{\mathrm{KL}}(p\,\Vert\,q)", "closed form for normals",
            np.log(2) + 2 / 8 - 0.5),
    ]),
    ("Tensors and functions", [
        Row("z[i] = W[i, j] v[j]", r"z_i = \textstyle\sum_j W_{ij} v_j",
            "an index missing on the left is summed", W @ V, {"W": W, "v": V}, probe="z"),
        Row("W v", r"W v", "matrix times vector", W @ V, {"W": W, "v": V}),
        Row("a . b", r"a \cdot b", "contraction", 11.0,
            {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}),
        Row("||v||", r"\lVert v\rVert_2", "`||v||_1` for the 1-norm", np.sqrt(14.0), {"v": V}),
        Row("v[0..1]", r"(v_0, v_1)", "slices include both ends", V[:2], {"v": V}),
        Row("\\x. x^2", r"x \mapsto x^2", "a function", 9.0, probe="q(3)"),
        Row("g >> h", r"h \circ g", "`g` first", 7.0, setup="g(x) = 2 x\nh(x) = x + 1\n",
            probe="q(3)"),
        Row("res(norm >> mlp(d, 4*d, d)) ** 3", r"f_3 \circ f_2 \circ f_1",
            "three copies, each with its own weights", None,
            setup="lin(n, m) ? W[m, n], b[m] = \\x. W x + b\n"
                  "mlp(n, h, m) = lin(n, h) >> relu >> lin(h, m)\nres(f) = \\x. x + f x\n"),
    ]),
    ("Recurrences", [
        Row("s[t] = s[t-1] + v[t]\ns[0] = 0", r"s_t = s_{t-1} + v_t,\quad s_0 = 0",
            "runs as one scan", np.array([0.0, 1.0, 3.0]), {"v": V}, probe="s"),
    ]),
]

# (what you might write, what it means, the rule): the two must parse alike
SAME = [
    ("f -x", "f (-x)", "spaced then glued: a minus sign, so `f` is applied"),
    ("f . g x", "f . (g x)", "contraction binds looser than application"),
    ("+[i] q[i] = 1", "(+[i] q[i]) = 1", "a sum stops before a comparison"),
    ("all[i] q[i] > 0", "all[i] (q[i] > 0)", "`all` and `any` do not"),
    ("a--b", "a", "`--` always starts a comment"),
    ("a-b", "a - b", "subtraction, spaced or not"),
]
# must be told apart: the first is not the second
DIFFERENT = [
    ("min[i] v[i]", "min [i] v[i]", "word binders must touch their `[`"),
    ("f((@[x] x^2 st x > 1), b)", "f(@[x] x^2 st x > 1, b)",
     "parenthesise `st` inside a call: it takes the commas"),
]

VIA = [
    ("fit via lbfgs(100) >> newton", "chained: each starts where the last stopped"),
    ("fit via adam(0.01, 500) batch 64 warmup 50 decay cosine", "stochastic"),
    ("fit via lbfgs seeds 0..9", "ten starts, the best kept"),
    ("fit via lsq disc u: cheb(32)", "a function unknown, as a Chebyshev series"),
    ("fit via rule(step) steps 500", "an optimizer written in SEL"),
    ("fit via root disc u: cheb(16)", "equations, not a minimum: `@[u: 0..1 -> R] 0 st u'(t) = u(t), u(0) = 1`"),
]


def solvers() -> dict[str, list[str]]:
    """Solver and option names, from the tables the solver itself reads."""
    return {
        "by gradient": sorted(plan.GRADIENT_METHODS),
        "without gradients": sorted(plan.FREE_METHODS),
        "games": sorted({"extragradient" if m == "eg" else m for m in plan.SADDLE_METHODS}
                        | {"gda"}),
        "ground states": sorted(plan.EIGEN_METHODS),
        "equations": sorted(plan.ROOT_METHODS),
        "options": sorted(plan.OPTIONS),
    }


# ------------------------------------------------------------------ Markdown

def _code(text: str) -> str:
    """Inline code for a table cell: a bar must be escaped even there."""
    return "<br>".join(f"`{line}`" for line in text.replace("|", "\\|").split("\n"))


def _math(tex: str) -> str:
    """Inline math GitHub shows as written: between plain dollars it drops the
    backslash of `\\,` and escapes `<` and `>` twice."""
    tex = tex.replace("<", r"\lt ").replace(">", r"\gt ")
    return f"$`{tex}`$"


def markdown() -> str:
    out = ["# SEL cheat sheet", "",
           "<!-- generated by tools/make_cheatsheet.py; edit that and run it -->", "",
           "Every row here is parsed, run, and compared with the mathematics beside it by",
           "`tests/test_cheatsheet.py`. The full language is in [GUIDE.md](GUIDE.md).", ""]
    for title, rows in SECTIONS:
        out += [f"## {title}", "", "| SEL | Means | |", "| --- | --- | --- |"]
        for r in rows:
            note = r.note.replace("|", "\\|")
            out.append(f"| {_code(r.sel)} | {_math(r.math)} | {note} |")
        out.append("")
    out += ["## Solvers: `NAME via ...`", "", "| | |", "| --- | --- |"]
    out += [f"| {_code(line)} | {note} |" for line, note in VIA]
    out += ["", *(f"- **{group}**: " + ", ".join(f"`{n}`" for n in names)
                  for group, names in solvers().items())]
    out += ["", "## Easy to misread", "", "| This | is | because |", "| --- | --- | --- |"]
    out += [f"| {_code(a)} | {_code(b)} | {why} |" for a, b, why in SAME]
    out += [f"| {_code(a)} | not {_code(b)} | {why} |" for a, b, why in DIFFERENT]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------- Typst

PREAMBLE = r'''#import "@preview/mitex:0.2.7": mi
#let navy = rgb("#14213d")
#let teal = rgb("#0a7e83")
#set page(width: 11in, height: 8.5in, margin: (x: 0.4in, top: 0.3in, bottom: 0.3in))
#set text(font: ("Libertinus Serif",), size: 9.2pt, fill: navy)
#show raw: set text(font: ("DejaVu Sans Mono",), size: 8pt, fill: rgb("#0b5563"))
#let row(a, b, c) = (a, b, text(size: 8.4pt, fill: luma(80), c))
#let sec(title, widths, ..rows) = block(breakable: false, width: 100%, below: 8pt)[
  #text(size: 10.5pt, weight: "bold", title)
  #v(-7pt)
  #line(length: 100%, stroke: 1pt + teal)
  #v(-7pt)
  #table(columns: widths, inset: (x: 3pt, y: 2.6pt), align: horizon,
    stroke: (x: none, y: 0.4pt + luma(215)), ..rows.pos().flatten())
]
'''


def _raw(text: str) -> str:
    lines = text.split("\n")
    quoted = ['raw("' + t.replace("\\", "\\\\").replace('"', '\\"') + '")' for t in lines]
    return "[" + " \\ ".join("#" + q for q in quoted) + "]"


def _prose(text: str) -> str:
    """Our notes: words, with `code` in backticks."""
    parts = text.split("`")
    return "[" + "".join("#" + f'raw("{p}");'.replace('""', '""') if i % 2 else
                         "".join("\\" + c if c in "#$*_[]<>@=+-/\\" else c for c in p)
                         for i, p in enumerate(_quote(parts))) + "]"


def _quote(parts: list[str]) -> list[str]:
    return [p.replace("\\", "\\\\").replace('"', '\\"') if i % 2 else p
            for i, p in enumerate(parts)]


def typst(version: str) -> str:
    out = [PREAMBLE,
           f'#align(center, text(size: 15pt, weight: "bold")[SEL cheat sheet '
           f'#text(size: 9pt, weight: "regular", fill: luma(90))[{version}]])',
           "#v(-4pt)", "#columns(2, gutter: 16pt)["]
    for title, rows in SECTIONS:
        out.append(f'#sec("{title}", (1.25fr, 1.2fr, 1fr),')
        for r in rows:
            math = r.math.replace("\\", "\\\\").replace('"', '\\"')
            out.append(f'  row({_raw(r.sel)}, mi("{math}"), {_prose(r.note)}),')
        out.append(")")
    out.append('#sec("Solvers: NAME via ...", (1.5fr, 1fr),')
    out += [f"  ({_raw(line)}, {_prose(note)})," for line, note in VIA]
    out += [f"  ({_prose(group)}, {_raw(' '.join(names))})," for group, names in solvers().items()]
    out.append(")")
    out.append('#sec("Easy to misread", (1.1fr, 1.1fr, 1.2fr),')
    out += [f"  row({_raw(a)}, {_raw(b)}, {_prose(why)})," for a, b, why in SAME]
    out += [f"  row({_raw(a)}, [not #{_raw(b)[2:-1]}], {_prose(why)})," for a, b, why in DIFFERENT]
    out += [")", "]"]
    return "\n".join(out) + "\n"


def release_version() -> str:
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as f:
        return "v" + tomllib.load(f)["project"]["version"]


def picture() -> bytes:
    """The sheet as the PNG a release attaches: the same source, version and
    resolution, so the bytes are the same (Typst renders them identically on
    macOS and Linux). CI holds CHEATSHEET.png to it."""
    import tempfile
    import typst as typesetter
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sel-cheat-sheet.typ"
        src.write_text(typst(release_version()), encoding="utf-8")
        page = typesetter.compile(str(src), format="png", ppi=180)
    assert isinstance(page, bytes), f"the sheet runs to {len(page)} pages"
    return page


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--typst", type=Path, metavar="DIR", help="write the Typst source there")
    ap.add_argument("--version", default="")
    ap.add_argument("--png", action="store_true", help="redraw CHEATSHEET.png")
    args = ap.parse_args()
    if args.png:
        (ROOT / "CHEATSHEET.png").write_bytes(picture())
    elif args.typst:
        args.typst.mkdir(parents=True, exist_ok=True)
        (args.typst / "sel-cheat-sheet.typ").write_text(typst(args.version), encoding="utf-8")
    else:
        (ROOT / "CHEATSHEET.md").write_text(markdown(), encoding="utf-8")


if __name__ == "__main__":
    main()
