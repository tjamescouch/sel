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
    assert "x = 2" in r.stdout          # x lands on a, by name (F40)
    assert "objective 0.5" in r.stdout  # and the objective is b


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
    ex = pathlib.Path(__file__).resolve().parent.parent / "examples" / "files" / "transformer"
    if not (ex / "markov2.txt").exists():       # generate, don't skip (F40)
        r = subprocess.run([sys.executable, str(ex / "make_data.py")],
                           capture_output=True, text=True, timeout=600, cwd=ex)
        assert r.returncode == 0, r.stderr
    r = _sel("run", "transformer.sel", cwd=ex)
    assert r.returncode == 0, r.stderr
    assert "argmin fit" in r.stdout


def test_run_selection_name_that_is_also_a_directory(tmp_path):
    # F39: a leading argument is a file only when spelled as one; a
    # selection whose name matches a directory (or file) still solves
    f = tmp_path / "p.sel"
    f.write_text("fit = @[x: R] (x - 1)^2\nfit via newton\n")
    (tmp_path / "fit").mkdir()
    r = _sel("run", "p.sel", "fit", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "argmin fit" in r.stdout and "x = 1" in r.stdout


def test_run_missing_file_names_it(tmp_path):
    r = _sel("run", "nofile.sel", cwd=tmp_path)
    assert r.returncode == 1
    assert "nofile.sel" in r.stderr and "Traceback" not in r.stderr


def test_run_concatenates_several_files(tmp_path):
    (tmp_path / "a.sel").write_text("k = 2\n")
    (tmp_path / "b.sel").write_text("f = @[x: R] (x - k)^2\nf via newton\n")
    r = _sel("run", str(tmp_path / "a.sel"), str(tmp_path / "b.sel"), "f")
    assert r.returncode == 0, r.stderr
    assert "converged" in r.stdout and "NOT" not in r.stdout


def test_run_reads_a_program_from_a_pipe(tmp_path):
    # F43: /dev/stdin and process substitution are programs too
    p = tmp_path / "p.sel"
    p.write_text("f = @[x: R] (x - 2)^2\nf via newton\n")
    r = subprocess.run(
        f"cat {p} | {sys.executable} -m sel run /dev/stdin",
        shell=True, capture_output=True, text=True, cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "x = 2" in r.stdout
