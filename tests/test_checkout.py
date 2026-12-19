"""The suite tests the checkout it sits in, not an install from elsewhere."""
import pathlib
import subprocess
import sys

import sel

PACKAGE = pathlib.Path(__file__).resolve().parents[1] / "src" / "sel"


def test_the_tests_import_this_checkout():
    assert pathlib.Path(sel.__file__).resolve().parent == PACKAGE


def test_so_do_the_processes_they_start(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import sel; print(sel.__file__)"],
                         cwd=tmp_path, check=True, capture_output=True, text=True)
    assert pathlib.Path(out.stdout.strip()).resolve().parent == PACKAGE
