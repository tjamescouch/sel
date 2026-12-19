"""Shape discovery runs on abstract unknowns: the same answers as evaluating
for real, without compiling the objective one operation at a time."""
import jax
import numpy as np
import pytest

import sel
from sel.evaluator import Evaluator
from sel.values import Slot, Store

NET = """
D = data(X, Y)
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
net = lin(5, 7) >> relu >> lin(7, 3) >> relu >> lin(3, 2)
fit = @ E[(x, y) ~ D] ||net(x) - y||^2
fit via lbfgs(3)
"""


def _net():
    rng = np.random.default_rng(0)
    return sel.Program(NET, data=dict(X=rng.normal(size=(20, 5)), Y=rng.normal(size=(20, 2))))


def test_the_solve_is_bit_for_bit_the_eager_one(monkeypatch):
    new = _net().run("fit")
    monkeypatch.setattr(Evaluator, "discover", Evaluator._discover)
    old = _net().run("fit")
    assert float(new.objective) == float(old.objective)
    assert new.values.keys() == old.values.keys()
    assert all(np.array_equal(new.values[k], old.values[k]) for k in old.values)


def test_deferred_starts_are_the_starts():
    slots = [Slot("a", (4, 9), "glorot"), Slot("b", (4,), "glorot"), Slot("c", (), "zeros"),
             Slot("d", (3, 5, 6), "glorot"), Slot("e", (11,), "normal"), Slot("f", (9, 4), "glorot")]
    now, later = Store(3), Store(3)
    later.pending = {}
    for s in slots:
        now.init(s)
        later.defer(s)
    pending, later.pending = later.pending, None
    later.fill(pending)
    assert np.array_equal(now.key, later.key)
    for s in slots:
        assert np.array_equal(now.values[s.id], later.values[s.id]), s


def test_the_objective_is_not_compiled_to_learn_its_shapes(monkeypatch):
    """A layer whose size nothing else uses: eager discovery compiles for it."""
    seen = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda name, secs, **kw: seen.append(name)
        if name == "/jax/core/compile/backend_compile_duration" else None)

    def compiles(n, find):
        p = sel.Program(f"w = @[a: [{n}], b: [{n}, {n}]] "
                        "||tanh(a b) - 1||^2 + ||cos(b) + exp(sin(b))||^2 + ||a||^2\n")
        counted = []

        def discover(self, fn, max_passes=8):
            k = len(seen)
            out = find(self, fn, max_passes)
            counted.append(len(seen) - k)
            return out
        monkeypatch.setattr(Evaluator, "discover", discover)
        p.run("w", via="lbfgs(1)")
        return counted[0]

    abstract, eager = Evaluator.discover, Evaluator._discover
    assert compiles(37, abstract) <= 2 < 6 <= compiles(41, eager)


def test_an_inner_selection_is_still_solved_for_real():
    p = sel.Program("inner(a) = @[y: R] (y - a)^2 + y^4\n"
                    "w = @[a: R] (inner(a) - 0.5)^2\n")
    a = float(np.asarray(p.run("w")["a"]))
    assert a == pytest.approx(0.5 + 2 * 0.5 ** 3, abs=1e-5)     # y = 1/2 is stationary there


def test_a_shape_error_reads_as_it_did():
    src = "A = [[1, 2], [3, 4]]\nw = @[x: [3]] ||A x||^2\n"
    with pytest.raises(sel.SelError, match=r"cannot apply a tensor of shape \(2, 2\)"):
        sel.Program(src).run("w")


@pytest.mark.parametrize("defs", ["D = train(windows(T, 3), 0.8)\nf(a) = E[(x, y) ~ D] a * sum(x)\n",
                                  "M = exp(T / 9)\nf(a) = a * sum(M)\n",
                                  "s[t] = s[t-1] + T[t]\ns[0] = 0\nf(a) = a * sum(s)\n"])
def test_a_definition_first_read_inside_a_trace_does_not_outlive_it(defs):
    p = sel.Program(defs, data={"T": np.arange(40) % 5})
    inside = float(jax.jit(lambda a: p.ev.value(p.ev.apply(p["f"], a)))(2.0))
    assert float(p.fn("f")(2.0)) == pytest.approx(inside)       # used to raise: leaked tracer


def test_a_recurrence_reads_at_top_level():
    """On JAX 0.6, the oldest supported, this raised for want of an eager scan."""
    p = sel.Program("V[t: 0..8] = V[t-1] + 1.0\nV[0] = [0.0, 0.0]\n")
    np.testing.assert_allclose(p.eval("V[8]"), [8.0, 8.0])
