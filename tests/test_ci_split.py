"""Every test file runs somewhere: on each pull request (the gate) or nightly.
tests/nightly.txt is the one list; tools/test_split.py reads it for CI."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_split", ROOT / "tools" / "test_split.py")
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)

ALL = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))


def test_every_name_in_nightly_txt_is_a_test_file():
    names = split.nightly_only()
    assert len(names) == len(set(names)), "a name is listed twice"
    missing = [n for n in names if f"test_{n}.py" not in ALL]
    assert not missing, f"tests/nightly.txt names files that are not there: {missing}"


def test_gate_and_nightly_only_are_every_file_once():
    gate = split.gate()
    held = [f"test_{n}.py" for n in split.nightly_only()]
    assert sorted(gate + held) == ALL


def test_shards_are_the_gate_once():
    gate = split.gate()
    for n in (1, 3, 4):
        parts = [split.shard(gate, i, n) for i in range(n)]
        assert sorted(f for p in parts for f in p) == gate
        assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_the_checks_every_pull_request_must_run_are_in_the_gate():
    gate = split.gate()
    for must in ("test_ci_split.py", "test_cheatsheet.py", "test_fuzz.py", "test_rosetta.py"):
        assert must in gate, f"{must} has to run on every pull request"
