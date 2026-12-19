"""The sidecar config (prog.sel.yaml): the program never references it, it
binds to the program's structure by name, drift is a hard error, and every
witness says when its strategy came from the sidecar."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402
from sel.config import parse_sidecar, scaffold  # noqa: E402
from sel.values import SelError  # noqa: E402

SRC = """
fit = @[x: R] (x - 3)^2
fit via newton
loss = (3 - 3)^2
"""


# ---------------------------------------------------------------- the subset parser

def test_subset_parser_reads_the_documented_shape():
    cfg = parse_sidecar(
        "# a comment\n"
        "fit:\n"
        "  via: adam(1e-3, 500) batch 64\n"
        "\n"
        "seed: 7\n"
        "chunk: 128\n"
        'name: "quoted: value"\n'
        "flag: true\n")
    assert cfg["fit"] == {"via": "adam(1e-3, 500) batch 64"}
    assert cfg["seed"] == 7 and cfg["chunk"] == 128
    assert cfg["name"] == "quoted: value" and cfg["flag"] is True


@pytest.mark.parametrize("bad, phrase", [
    ("fit:\n\tvia: newton\n", "tabs"),
    ("fit:\n  deeper:\n", "one level"),
    ("  via: newton\n", "without a `key:` block"),
    ("fit: [a, b]\n", "lists"),
    ("just words\n", "expected `key"),
])
def test_subset_parser_rejects_whats_outside_the_subset(bad, phrase):
    with pytest.raises(SelError, match=phrase):
        parse_sidecar(bad, "t.yaml")


# ---------------------------------------------------------------- binding and precedence

def test_sidecar_is_discovered_and_wins_over_the_via_line(tmp_path):
    f = tmp_path / "prog.sel"
    f.write_text(SRC)
    (tmp_path / "prog.sel.yaml").write_text("fit:\n  via: lbfgs\nseed: 5\nchunk: 64\n")
    p = sel.load(f)
    w = p.run("fit")
    assert w.method == "lbfgs"                    # sidecar beat `fit via newton`
    assert w.via_origin == "prog.sel.yaml"
    assert "strategy from prog.sel.yaml" in repr(w)
    assert p.ev.store.seed == 5 and p.ev.chunk == 64
    assert abs(float(np.asarray(w["x"])) - 3) < 1e-8

    w2 = p.run("fit", via="newton")               # an explicit call beats the sidecar
    assert w2.method == "newton" and w2.via_origin is None


def test_without_sidecar_nothing_changes(tmp_path):
    f = tmp_path / "prog.sel"
    f.write_text(SRC)
    w = sel.load(f).run("fit")
    assert w.method == "newton" and w.via_origin is None
    assert "strategy from" not in repr(w)


def test_explicit_arguments_beat_the_sidecar_settings(tmp_path):
    f = tmp_path / "prog.sel"
    f.write_text(SRC)
    (tmp_path / "prog.sel.yaml").write_text("seed: 5\n")
    assert sel.load(f, seed=9).ev.store.seed == 9
    assert sel.load(f, config=False).ev.store.seed == 0


# ---------------------------------------------------------------- drift is an error

def test_config_naming_a_missing_selection_is_an_error():
    with pytest.raises(SelError, match="no selection 'fitt'.*its selections are: fit"):
        sel.Program(SRC, config={"fitt": {"via": "lbfgs"}})


def test_unknown_entries_and_reserved_keys_are_errors():
    with pytest.raises(SelError, match="takes only `via`"):
        sel.Program(SRC, config={"fit": {"via": "lbfgs", "steps": 9}})
    with pytest.raises(SelError, match="not a setting"):
        sel.Program(SRC, config={"typo": 3})
    with pytest.raises(SelError, match="dtype must be f32 or f64"):
        sel.Program(SRC, config={"dtype": "single"})
    with pytest.raises(SelError, match="seed must be a non-negative integer"):
        sel.Program(SRC, config={"seed": "many"})


# ---------------------------------------------------------------- the extractor

def test_scaffold_round_trips_the_via_lines(tmp_path):
    from sel.parser import parse
    text = scaffold("prog.sel", parse(SRC))
    cfg = parse_sidecar(text, "prog.sel.yaml")
    assert cfg == {"fit": {"via": "newton"}}
    # and what it extracts is accepted back whole
    p = sel.Program(SRC, config=cfg)
    assert p.run("fit").method == "newton"


def test_config_cmd_writes_the_sidecar_once(tmp_path, capsys):
    from sel.__main__ import main
    f = tmp_path / "prog.sel"
    f.write_text(SRC)
    assert main(["config", str(f), "--write"]) == 0
    assert (tmp_path / "prog.sel.yaml").exists()
    assert main(["config", str(f), "--write"]) == 1   # refuses to overwrite
