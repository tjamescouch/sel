"""The language is frozen: its surface is LANGUAGE.json, and this fails when
the implementation's own tables no longer say what that file says.

A failure here is not a bug to fix in this file. See tools/language_surface.py
for what to do."""
import importlib.util
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "language_surface", ROOT / "tools" / "language_surface.py")
language_surface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(language_surface)

HOW = ("The language is frozen (see tools/language_surface.py). If James has "
       "agreed to this change, give it a pull request of its own: raise "
       "LANGUAGE by one there and run `python tools/language_surface.py --write`. "
       "sel2rtl and sel2metal then follow.")


def test_the_surface_is_the_committed_one():
    committed = json.loads((ROOT / "LANGUAGE.json").read_text(encoding="utf-8"))
    now = json.loads(language_surface.render(language_surface.surface()))
    changes = language_surface.differences(committed, now)
    assert not changes, "the language's surface changed:\n  " + "\n  ".join(changes) + "\n" + HOW


def test_a_change_to_the_surface_raises_the_language_number():
    """The number in the file is the one in the tool, so a rewrite that forgot
    to raise it is caught by the reviewer reading one line of the diff."""
    committed = json.loads((ROOT / "LANGUAGE.json").read_text(encoding="utf-8"))
    assert committed["language"] == language_surface.LANGUAGE


def test_differences_names_what_changed():
    old = {"lexer": {"keywords": ["st", "via"]}, "solving": {"solvers": ["newton"]}}
    new = {"lexer": {"keywords": ["st", "via", "let"]}, "solving": {"solvers": []},
           "extra": 1}
    got = language_surface.differences(old, new)
    assert 'added to lexer.keywords: "let"' in got
    assert 'removed from solving.solvers: "newton"' in got
    assert "added extra: 1" in got
