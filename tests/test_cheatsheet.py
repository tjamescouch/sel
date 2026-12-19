"""The cheat sheet says what the language does: each row is parsed, printed,
run, and compared with the mathematics it stands beside."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from sel import Program, parse, parse_expr, to_ascii, to_unicode
from sel.solvers import plan

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("make_cheatsheet", ROOT / "tools" / "make_cheatsheet.py")
sheet = importlib.util.module_from_spec(spec)
__import__("sys").modules["make_cheatsheet"] = sheet
spec.loader.exec_module(sheet)

ROWS = [r for _, rows in sheet.SECTIONS for r in rows]


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.sel)
def test_row_round_trips(row):
    tree = row.tree()
    back = parse if isinstance(tree, list) else parse_expr
    assert back(to_ascii(tree)) == tree
    assert back(to_unicode(tree)) == tree


@pytest.mark.parametrize("row", [r for r in ROWS if r.expect is not None], ids=lambda r: r.sel)
def test_row_means_its_mathematics(row):
    body = row.sel if row.is_statement() else f"q = {row.sel}"
    text = f"{row.setup}{body}\n" + (f"out = {row.probe}\n" if row.probe else "")
    p = Program(text, data=dict(row.data))
    if row.sel.startswith("@"):
        w = p.run("q")
        assert w.converged, w
        got = next(iter(w.values.values()))
    else:
        got = p.ev.value(p["out" if row.probe else "q"])
    np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(row.expect, dtype=float),
                               atol=1e-5)


def test_every_row_is_run_but_the_one_with_weights():
    """`**` is the one row without a number; its claim is fresh weights per copy."""
    (row,) = [r for r in ROWS if r.expect is None]
    p = Program(row.setup + "d = 2\nnet = " + row.sel + "\nfit = @[net] ||net x - y||^2\n"
                "fit via adam(0.001, 1)",
                data={"x": np.ones(2), "y": np.zeros(2)})
    weights = [np.asarray(v) for v in p.run("fit").values.values() if np.ndim(v) == 2]
    assert len(weights) == 6                        # three copies of a two-layer net
    assert not np.allclose(weights[0], weights[2])


@pytest.mark.parametrize("a, b, why", sheet.SAME)
def test_same(a, b, why):
    assert parse_expr(a) == parse_expr(b)


@pytest.mark.parametrize("a, b, why", sheet.DIFFERENT)
def test_different(a, b, why):
    tree = parse_expr(a)
    try:
        other = parse_expr(b)
    except Exception:
        return
    assert other != tree


def test_every_option_on_the_sheet_is_one_the_solver_takes():
    data = {"X": np.eye(2), "y": np.ones(2)}
    values = {"disc": "disc u: cheb(4)", "decay": "decay cosine", "seeds": "seeds 0..1",
              "start": "start w: y", "inner": "inner R: closed"}
    for opt in plan.OPTIONS:
        solver = "rule(step)" if opt == "steps" else "adam(0.1, 2)"
        p = Program(f"step(x, g) = x - 0.1 g\nfit = @ ||y - X ?w||^2\n"
                    f"fit via {solver} {values.get(opt, f'{opt} 2')}", data=data)
        assert plan.strategy_plan(p.ev, "fit", None).method in ("adam", "rule")
    with pytest.raises(Exception, match="unknown strategy option 'nonesuch'"):
        p = Program("fit = @ ||y - X ?w||^2\nfit via adam(0.1, 2) nonesuch 2", data=data)
        plan.strategy_plan(p.ev, "fit", None)


def test_via_lines_name_real_solvers():
    for line, _ in sheet.VIA:
        (stmt,) = parse(line)
        for opt in stmt.options:
            assert opt.key in plan.OPTIONS, line
        p = Program("step(x, g) = x - 0.1 g\nfit = @ ||y - X ?w||^2\n" + line,
                    data={"X": np.eye(2), "y": np.ones(2)})
        assert plan.strategy_plan(p.ev, "fit", None).method


def test_the_committed_sheet_is_current():
    assert (ROOT / "CHEATSHEET.md").read_text(encoding="utf-8") == sheet.markdown(), \
        "run python tools/make_cheatsheet.py"
