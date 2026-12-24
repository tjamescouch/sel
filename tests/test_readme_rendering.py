"""What GitHub does to these pages, checked on the source: math it would refuse
or mangle, and rows of the gallery that do not line up."""
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).parent.parent
PAGES = [p for pat in ("*.md", "docs/*.md", "examples/*.md", "examples/files/*/README.md") for p in ROOT.glob(pat)]
# macros GitHub's math renderer refuses, with an error in place of the formula
REFUSED = r"\\(operatorname|newcommand|renewcommand|def|let|require|href|includegraphics|style|class|cssId|unicode|bbox)(?![A-Za-z])"


def problems(text):
    out, prose, block = [], [], None
    for line in text.split("\n"):
        if line.startswith("```"):
            if block is None:
                block = line[3:]
            else:
                block = None
        elif block is None:
            prose.append(line)
        elif block == "math" and re.search(REFUSED, line):
            out.append(f"refused macro: {line}")
    prose = "\n".join(prose)
    out += [f"refused macro: {x}" for x in re.findall(r"\$`(.+?)`\$", prose) if re.search(REFUSED, x)]
    out += [f"use \\lt or \\gt: {x}" for x in re.findall(r"\$`(.+?)`\$", prose) if re.search("[<>]", x)]
    prose = re.sub(r"`[^`\n]*`", "", re.sub(r"\$`.+?`\$", "", prose))
    for x in re.findall(r"(?<![\\$\w])\$([^$]+?)\$(?!\w)", prose):
        # plain dollars: `\,` arrives as a comma, and `<` escaped twice
        if re.search(REFUSED + r"|\\[^A-Za-z\s]|[<>]", x):
            out.append(f"write $`...`$, with \\lt and \\gt: {x}")
    out += [f"not read as math: {x}" for x in re.findall(r"\w-\$[^$\n]+\$", prose)]
    return out


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_math_survives_github(page):
    assert problems(page.read_text()) == []


def test_the_check_sees_each_problem():
    for bad in (r"$a\,b$", "$a < b$", r"$`a < b`$", "the same-$l$ states", "```math\n\\operatorname{f}\n```"):
        assert problems(bad), bad
    assert problems("$a_b$, $`a\\,b \\lt c`$ and `$x < y$`\n\n```math\na < b\\,c\n```") == []


def test_gallery_rows_line_up():
    text = (ROOT / "examples" / "README.md").read_text()
    table = text[text.index("<table>"):text.index("</table>")]
    rows = [r.count("<td") for r in table.split("<tr>")[1:]]
    assert set(rows[:-1]) == {6} and 1 <= rows[-1] <= 6, rows
