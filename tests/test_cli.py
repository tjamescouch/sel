"""The command line: `sel run` and `sel compile` on self-contained programs,
with --data taking k=v scalars beside .npz paths. This is the contract a
pure-sel repository (no python of its own) stands on."""
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("jax")


def _sel(*args, cwd=None):
    return subprocess.run(
        [sys.executable, "-m", "sel", *args],
        capture_output=True, text=True, timeout=600, cwd=cwd,
    )


def test_run_with_scalar_data(tmp_path):
    f = tmp_path / "p.sel"
    f.write_text("f = @[x: R] (x - a)^2 + b\nf via newton\n")
    r = _sel("run", str(f), "f", "--data", "a=2", "--data", "b=0.5")
    assert r.returncode == 0, r.stderr
    assert "converged" in r.stdout and "NOT" not in r.stdout
    assert "2" in r.stdout  # x lands on a


def test_run_without_required_data_fails_loudly(tmp_path):
    f = tmp_path / "p.sel"
    f.write_text("f = @[x: R] (x - a)^2\nf via newton\n")
    r = _sel("run", str(f), "f")
    assert r.returncode == 1
    assert "unknown name" in r.stderr


def test_compile_with_scalar_data(tmp_path):
    f = tmp_path / "p.sel"
    f.write_text("f = @[x: R] (x - a)^2\nf via newton\n")
    out = tmp_path / "p.py"
    r = _sel("compile", str(f), "-o", str(out), "--data", "a=2")
    assert r.returncode == 0, r.stderr
    assert out.exists() and "jax" in out.read_text()


def test_run_the_transformer_example_end_to_end():
    ex = pathlib.Path(__file__).resolve().parent.parent / "examples" / "transformer"
    if not (ex / "markov2.txt").exists():
        pytest.skip("transformer corpus not generated")
    r = _sel("run", "transformer.sel", cwd=ex)
    assert r.returncode == 0, r.stderr
    assert "argmin fit" in r.stdout


def test_run_concatenates_several_files(tmp_path):
    (tmp_path / "a.sel").write_text("k = 2\n")
    (tmp_path / "b.sel").write_text("f = @[x: R] (x - k)^2\nf via newton\n")
    r = _sel("run", str(tmp_path / "a.sel"), str(tmp_path / "b.sel"), "f")
    assert r.returncode == 0, r.stderr
    assert "converged" in r.stdout and "NOT" not in r.stdout
