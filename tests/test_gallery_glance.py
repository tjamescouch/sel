"""The gallery's "At a glance" tiles stay in alphabetical order."""
import pathlib
import re

PAGE = pathlib.Path(__file__).resolve().parents[1] / "examples" / "README.md"


def test_tiles_are_alphabetical():
    glance = PAGE.read_text().split("## At a glance", 1)[1].split("</table>", 1)[0]
    names = re.findall(r'<td [^>]*><a href="files/(\w+)/README\.md">', glance)
    assert len(names) == glance.count("<td ") > 0
    assert names == sorted(names)
