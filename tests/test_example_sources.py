"""An example's program carries no commentary: its page has the formula and the
prose. The one exception names the axis of its picture, which sellab reads."""
import pathlib
import re

import pytest

FILES = pathlib.Path(__file__).resolve().parent.parent / "examples" / "files"


@pytest.mark.parametrize("path", sorted(FILES.glob("*/*.sel")), ids=lambda p: p.stem)
def test_the_program_speaks_for_itself(path):
    for line in path.read_text().splitlines():
        code = re.sub(r'"[^"]*"', '""', line)
        assert "--" not in code or re.match(r"-- xaxis: ", line), line
