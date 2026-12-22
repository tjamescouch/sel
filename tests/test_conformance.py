"""sel passes its own conformance suite: every case under conformance/cases
does what its comments say, and conformance/suite.json is what running them
gives. sel2rtl and sel2metal run the same file."""
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "make_conformance", ROOT / "tools" / "make_conformance.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

SUITE = json.loads(mc.SUITE.read_text(encoding="utf-8"))
FILES = sorted(mc.CASES.rglob("*.sel"))
HOW = "run `python tools/make_conformance.py --write` and read the diff"


def test_every_case_file_is_in_the_suite_and_the_reverse():
    on_disk = {f.relative_to(mc.CASES).with_suffix("").as_posix() for f in FILES}
    in_suite = {c["id"] for c in SUITE["cases"]}
    assert on_disk == in_suite, HOW


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(mc.CASES).as_posix())
def test_case(path):
    fresh = mc.measure(mc.read_case(path))
    committed = {"language": SUITE["language"],
                 "cases": [c for c in SUITE["cases"] if c["id"] == fresh["id"]]}
    problems = mc.compare(committed, {"language": SUITE["language"], "cases": [fresh]})
    assert not problems, "\n".join(problems) + "\n" + HOW


def _case(tmp_path, monkeypatch, text):
    monkeypatch.setattr(mc, "CASES", tmp_path)
    f = tmp_path / "c.sel"
    f.write_text(text)
    return mc.read_case(f)


def test_a_stated_value_sel_disagrees_with_is_rejected(tmp_path, monkeypatch):
    case = _case(tmp_path, monkeypatch, "-- expect a = 5 within 1e-9\na = 2 + 2\n")
    with pytest.raises(mc.CaseError, match="off by 1"):
        mc.measure(case)


def test_a_wrong_shape_is_rejected(tmp_path, monkeypatch):
    case = _case(tmp_path, monkeypatch, "-- expect a = [4, 4] within 1e-9\na = 2 + 2\n")
    with pytest.raises(mc.CaseError, match="shape"):
        mc.measure(case)


def test_running_is_not_a_refusal(tmp_path, monkeypatch):
    case = _case(tmp_path, monkeypatch, "-- expect a refused\na = 2 + 2\n")
    with pytest.raises(mc.CaseError, match="it ran"):
        mc.measure(case)


def test_a_verdict_sel_does_not_give_is_rejected(tmp_path, monkeypatch):
    case = _case(tmp_path, monkeypatch,
                 "-- expect r converged\nr = @[x: R] 0 st x^2 = 0 - 1\nr via root start x: 0.5\n")
    with pytest.raises(mc.CaseError, match="converged is False"):
        mc.measure(case)


def test_a_case_needs_an_expectation_it_can_read(tmp_path, monkeypatch):
    with pytest.raises(mc.CaseError, match="no '-- expect' line"):
        _case(tmp_path, monkeypatch, "a = 1\n")
    with pytest.raises(mc.CaseError, match="not an expectation"):
        _case(tmp_path, monkeypatch, "-- expect a is nice\na = 1\n")


def test_compare_lets_sels_own_value_move_inside_its_tolerance_only():
    def suite(v, source="a = 1\n"):
        return {"language": 1, "cases": [{"id": "x", "tags": [], "source": source, "checks": [
            {"kind": "value", "name": "a", "shape": [], "atol": 1e-6, "value": [v], "from": "sel"}]}]}
    assert mc.compare(suite(1.0), suite(1.0 + 1e-9)) == []
    assert "moved by" in mc.compare(suite(1.0), suite(1.0 + 1e-3))[0]
    assert "changed since" in mc.compare(suite(1.0), suite(1.0, "a = 2\n"))[0]
