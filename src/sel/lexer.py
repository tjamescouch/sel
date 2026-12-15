"""Lexer for the Selection Calculus surface language.

The lexer is deliberately stateless about meaning. It does not decide whether
`+[` is a sum or whether `||` opens or closes a norm; it records, for every
token, whether whitespace came before it and whether the next token is glued to
it, and the parser decides from its position.

Responsibilities:
  * ASCII tokens, with maximal munch for multi-character operators
  * `$name` escapes and raw Unicode input, normalised to one ASCII spelling
  * word aliases (argmin, min[, sum[ ...) for readable / Unicode round-trips
  * statement boundaries: a newline ends a statement unless the next line is
    indented, brackets are open, or the line ends in an operator or keyword
    that needs a right-hand side
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def format_error(msg: str, line: int, col: int, src_line: str) -> str:
    caret = " " * max(col - 1, 0) + "^"
    return f"line {line}, col {col}: {msg}\n    {src_line}\n    {caret}"


class LexError(Exception):
    def __init__(self, msg: str, line: int, col: int, src_line: str = ""):
        super().__init__(msg)
        self.msg, self.line, self.col, self.src_line = msg, line, col, src_line

    def __str__(self) -> str:
        return format_error(self.msg, self.line, self.col, self.src_line)


@dataclass
class Token:
    kind: str            # NAME NUM STR OP KW NEWLINE EOF
    value: str
    line: int
    col: int             # 1-based
    length: int = 1      # characters in the source (Unicode may map 1 -> many)
    space_before: bool = True
    glued_next: bool = False

    @property
    def end(self) -> int:
        return self.col + self.length

    def is_op(self, *vals: str) -> bool:
        return self.kind == "OP" and (not vals or self.value in vals)

    def is_kw(self, *vals: str) -> bool:
        return self.kind == "KW" and (not vals or self.value in vals)

    def describe(self) -> str:
        if self.kind == "NEWLINE":
            return "end of line"
        if self.kind == "EOF":
            return "end of input"
        return f"'{self.value}'"


# ------------------------------------------------------------------ tables

KEYWORDS = frozenset("st where via int all any and or not".split())

# Words that are always operators.
WORD_OPS = {"argmin": "@", "argmax": "@+"}

# Words that become binder operators only when glued to '['.
# `min(a, b)` stays an ordinary function call; `min[c] f` is the min binder.
BRACKET_WORDS = {"min": "_", "max": "^", "softmin": "%", "softmax": "%-",
                 "sum": "+", "prod": "*"}

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "iota": "ι", "kappa": "κ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Xi": "Ξ", "Pi": "Π", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
# Deliberately absent: lowercase lambda (λ is the lambda operator) and
# Sigma (Σ is the sum operator).
GREEK_CHARS = {ch: name for name, ch in GREEK.items()}

UNICODE_OPS = {
    "‖": "||", "λ": "\\", "≤": "<=", "≥": ">=", "≠": "!=", "∼": "~",
    "→": "->", "·": ".", "×": "*", "∇": "'", "Σ": "+", "∑": "+", "∏": "*",
}
UNICODE_WORDS = {
    "∀": ("KW", "all"), "∃": ("KW", "any"), "∫": ("KW", "int"),
    "𝔼": ("NAME", "E"), "∞": ("NAME", "inf"),
    "ℝ": ("NAME", "R"), "ℤ": ("NAME", "Z"), "𝔹": ("NAME", "B"),
}
ESCAPES = {
    "a": ("KW", "all"), "e": ("KW", "any"), "int": ("KW", "int"),
    "inf": ("NAME", "inf"),
}

MULTI_OPS = ("@+", "||", ">>", "**", "..", "<=", ">=", "!=", "->")
SINGLE_OPS = frozenset("@+-*/^_%'.,;:()[]~=<>&?\\")

NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
IDENT_REST_RE = re.compile(r"[A-Za-z0-9_]*")
ESCAPE_RE = re.compile(r"\$([A-Za-z]+)")

# A line ending in one of these continues onto the next line.
CONTINUATION_OPS = frozenset({
    "+", "-", "*", "/", "^", "**", ".", ">>", "&", "=", "<", "<=", ">", ">=",
    "!=", "..", "->", ",", "(", "[", "~", ":", ";", "\\", "@", "@+", "?",
})
CONTINUATION_KWS = frozenset({"st", "where", "via", "and", "or", "not"})


# ------------------------------------------------------------------ lexing

def _is_ident_start(c: str) -> bool:
    return (c.isascii() and c.isalpha()) or c in GREEK_CHARS


def lex_line(text: str, line_no: int) -> list[Token]:
    toks: list[Token] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in " \t\r":
            i += 1
            continue
        if text.startswith("--", i):
            break
        col = i + 1

        if c == '"':
            j, buf = i + 1, []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                raise LexError("string is not closed", line_no, col, text)
            toks.append(Token("STR", "".join(buf), line_no, col, j + 1 - i))
            i = j + 1
            continue

        if c in "0123456789":
            m = NUM_RE.match(text, i)
            toks.append(Token("NUM", m.group(), line_no, col, m.end() - i))
            i = m.end()
            continue

        if _is_ident_start(c):
            m = IDENT_REST_RE.match(text, i + 1)
            word = GREEK_CHARS.get(c, c) + text[i + 1:m.end()]
            length = m.end() - i
            glued_bracket = m.end() < n and text[m.end()] == "["
            if word in KEYWORDS:
                toks.append(Token("KW", word, line_no, col, length))
            elif word in WORD_OPS:
                toks.append(Token("OP", WORD_OPS[word], line_no, col, length))
            elif word in BRACKET_WORDS and glued_bracket:
                toks.append(Token("OP", BRACKET_WORDS[word], line_no, col, length))
            else:
                toks.append(Token("NAME", word, line_no, col, length))
            i = m.end()
            continue

        if c == "$":
            m = ESCAPE_RE.match(text, i)
            if not m:
                raise LexError("'$' must be followed by a name, e.g. $theta",
                               line_no, col, text)
            kind, value = ESCAPES.get(m.group(1), ("NAME", m.group(1)))
            toks.append(Token(kind, value, line_no, col, m.end() - i))
            i = m.end()
            continue

        if c in UNICODE_OPS:
            toks.append(Token("OP", UNICODE_OPS[c], line_no, col, 1))
            i += 1
            continue
        if c in UNICODE_WORDS:
            kind, value = UNICODE_WORDS[c]
            toks.append(Token(kind, value, line_no, col, 1))
            i += 1
            continue

        for op in MULTI_OPS:
            if text.startswith(op, i):
                toks.append(Token("OP", op, line_no, col, len(op)))
                i += len(op)
                break
        else:
            if c in SINGLE_OPS:
                toks.append(Token("OP", c, line_no, col, 1))
                i += 1
            else:
                raise LexError(f"unexpected character {c!r}", line_no, col, text)

    for k, t in enumerate(toks):
        t.space_before = k == 0 or toks[k - 1].end != t.col
        t.glued_next = k + 1 < len(toks) and toks[k + 1].col == t.end
    return toks


def _continues(prev: Token) -> bool:
    if prev.kind == "OP":
        return prev.value in CONTINUATION_OPS
    if prev.kind == "KW":
        return prev.value in CONTINUATION_KWS
    return False


def tokenize(src: str) -> list[Token]:
    out: list[Token] = []
    depth = 0
    lines = src.split("\n")
    for line_no, text in enumerate(lines, 1):
        toks = lex_line(text, line_no)
        if not toks:
            continue
        if out:
            prev = out[-1]
            indented = text[:1] in (" ", "\t")
            if not (indented or depth > 0 or _continues(prev)):
                out.append(Token("NEWLINE", "\n", prev.line, prev.end, 0))
        for t in toks:
            if t.is_op("(", "["):
                depth += 1
            elif t.is_op(")", "]"):
                depth = max(0, depth - 1)
            out.append(t)
    last = len(lines)
    out.append(Token("EOF", "", last, len(lines[-1]) + 1 if lines else 1, 0))
    return out
