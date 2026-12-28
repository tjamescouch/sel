"""The core budget (roadmap section 5): the grammar is the scarce resource.

Two numbers may only grow with a written justification in the release notes:
syntax forms (node dataclasses) and builtins (names callable from SEL that are
not defined in SEL). This test prints them and pins them, so any change shows
up in review. Moving a builtin into prelude.sel lowers the second number and
is a win."""
import dataclasses
import pytest

jax = pytest.importorskip("jax")

from sel import nodes as N  # noqa: E402
from sel.builtins import make_builtins  # noqa: E402

# v0.6 baseline. Raising either number needs a justification in the release
# notes that cites the admission tests (roadmap section 4).
# v0.6: +4 builtins (sg, topk, sort, concat), admitted by the December 2026
# stress-test report (MeanFlow/TRM detach, block-sparse attention, ranking,
# input assembly); none is expressible in SEL (sg needs the stop_gradient
# primitive, topk/sort need lax sorting, concat changes shape). transpose,
# from the same report, went to prelude.sel instead.
# v0.9: +1 form (All, the ':' whole-axis index) and +1 builtin (select, the
# elementwise conditional), admitted by the December 2026 feature requests
# from the denoise/vortex/blowup/nls3d builds (NOTES: "the feature requests
# from the example builds"); neither is expressible in SEL (':' needs a shape
# the program cannot name, select needs where's value-level masking -- mask
# arithmetic propagates the unchosen branch's NaN).
# v0.9 (same report series): +9 builtins (mod, floor, reshape, len, logdet,
# atan2, erf, log1p, expm1), admitted by the December 2026 basic-builtins
# request: none is expressible in SEL (remainder, rounding, shape change, a
# static length, slogdet and the special functions all need primitives), and
# everything that was expressible (eye, diag, trace, outer, cumsum, roll,
# tan, sinh, cosh) went to prelude.sel instead.
# Language 3: +2 builtins (rng, rngstep), the random stream a program carries
# itself: neither is expressible in SEL (there is no xor, and rng's starting
# states are tens of millions of steps apart). rngunit went to prelude.sel.
SYNTAX_FORMS = 34
BUILTINS = 70


def test_syntax_form_count():
    forms = [n for n in vars(N).values() if dataclasses.is_dataclass(n)]
    print(f"\nsyntax forms: {len(forms)}")
    assert len(forms) <= SYNTAX_FORMS, \
        f"nodes.py grew to {len(forms)} forms; the budget is {SYNTAX_FORMS}"


def test_builtin_count():
    names = sorted(make_builtins().vars)
    print(f"builtins: {len(names)}")
    assert len(names) <= BUILTINS, \
        f"builtins grew to {len(names)}: {names}"


def test_dx_dy_are_sel_not_builtins():
    env = make_builtins()
    for name in ("dx", "dy", "lap", "lap3"):
        assert name not in env.vars, f"'{name}' must live in prelude.sel, not builtins.py"
