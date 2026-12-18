"""Golden tests: every spec example parses, and both printers round-trip."""
from pathlib import Path

import pytest

from sel import parse, to_ascii, to_unicode

CORPUS = (Path(__file__).parent.parent / "examples" / "files" / "rosetta.sel").read_text()


def statements():
    """Split the corpus into statements (a statement plus its indented lines)."""
    chunks, cur = [], []
    for line in CORPUS.splitlines():
        code = line.split("--")[0].rstrip()
        if not code:
            continue
        if line[:1] in " \t" and cur:
            cur.append(line)
        else:
            if cur:
                chunks.append("\n".join(cur))
            cur = [line]
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def test_whole_corpus_parses():
    assert len(parse(CORPUS)) == len(statements()) == 48


@pytest.mark.parametrize("src", statements())
def test_ascii_round_trip(src):
    tree = parse(src)
    printed = to_ascii(tree)
    assert parse(printed) == tree
    assert to_ascii(parse(printed)) == printed          # canonical form is a fixed point


@pytest.mark.parametrize("src", statements())
def test_unicode_round_trip(src):
    tree = parse(src)
    assert parse(to_unicode(tree)) == tree
