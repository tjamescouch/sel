"""The PLL example end to end: both experiments, every check."""
import importlib.util
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")

here = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("pll_run", here / "run.py")
run = importlib.util.module_from_spec(_spec)
sys.modules["pll_run"] = run
_spec.loader.exec_module(run)


def test_pll_tunes_and_finds_the_score_detector():
    r = run.solve()
    run.check(r)
