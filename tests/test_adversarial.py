"""The adversarial programs: ill-conditioned, infeasible, unbounded, started
on a saddle, overflowing. Each states what must be true of it, and where sel
cannot solve one it must say so. A wrong claim here is the failure these
exist to catch."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("adversarial_run", ROOT / "adversarial" / "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
mc = run.mc

SUITE = json.loads(mc.SUITE.read_text(encoding="utf-8"))
FILES = sorted(mc.CASES.rglob("*.sel"))
HOW = "run `python adversarial/run.py --write` and read the diff"


def test_every_case_file_is_in_the_suite_and_the_reverse():
    on_disk = {f.relative_to(mc.CASES).with_suffix("").as_posix() for f in FILES}
    assert on_disk == {c["id"] for c in SUITE["cases"]}, HOW
    assert len(FILES) >= 34


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_case(path):
    fresh = mc.measure(mc.read_case(path))
    committed = {"language": SUITE["language"],
                 "cases": [c for c in SUITE["cases"] if c["id"] == fresh["id"]]}
    problems = mc.compare(committed, {"language": SUITE["language"], "cases": [fresh]})
    assert not problems, "\n".join(problems) + "\n" + HOW


def test_the_known_weaknesses_are_marked_and_few():
    marked = sorted(f.stem for f in FILES if "KNOWN WEAKNESS" in f.read_text())
    assert marked == ["long-chain", "overflow-one-step-away"]
