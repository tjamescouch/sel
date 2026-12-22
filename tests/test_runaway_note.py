"""The note that says an objective "appears unbounded" is for iterates that
ran away in the direction being sought. A minimisation that stops with the
objective still at 1e282 has not run away below: it started far up a wall."""
import sel


def note(src):
    w = sel.Program(src).run("f")
    return bool(w.converged), w.note


def test_a_minimisation_stuck_high_is_not_called_unbounded_below():
    # convex, minimum 2 at x = 0; from 17 each Newton step gains 1/40
    converged, text = note("f = @[x: R] exp(40 x) + exp(0 - 40 x)\n"
                           "f via newton start x: 17.0\n")
    assert not converged
    assert "unbounded" not in text, text
    assert "far up a steep wall" in text, text


def test_a_real_runaway_still_says_so():
    converged, text = note("f = @[x: R] x\n")
    assert not converged
    assert "unbounded below" in text, text
    converged, text = note("f = @[x: R] 0 - exp(x)\n")
    assert not converged
    assert "unbounded" in text or "not finite" in text, text
