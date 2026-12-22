"""A whole number to a whole power is a whole number only where the answer is
one that fits. An integer array raised to a negative or a large power used to
come back as whatever the overflow left: 10^(k - 6) over an index k gave
-2017612633061982208 for 1e-6, with no error."""
import importlib.util
import math

import numpy as np

import sel


def value(src, name):
    return np.asarray(sel.Program(src).eval(name))


def test_a_negative_power_of_an_index_is_a_fraction():
    got = value("s[k: 0..12] = 10^(k - 6)\n", "s")
    assert np.allclose(got, 10.0 ** (np.arange(13) - 6.0), rtol=1e-15, atol=0)
    assert np.array_equal(value("b[k: 0..2] = 2^(0 - k)\n", "b"), [1.0, 0.5, 0.25])


def test_a_power_too_large_for_an_integer_is_not_wrapped():
    assert float(value("a[k: 0..70] = 2^k\nb = a[70]\n", "b")) == 2.0 ** 70
    assert float(value("a = 2^70\n", "a")) == 2.0 ** 70


def test_a_small_whole_power_is_still_a_whole_number():
    got = value("a = 2^10\n", "a")
    assert got == 1024 and np.issubdtype(got.dtype, np.integer)
    # and can still pick an element
    assert float(value("v = [5.0, 6.0, 7.0, 8.0, 9.0]\nw = v[2^2]\n", "w")) == 9.0


def test_the_scaled_problem_this_was_found_in_solves():
    src = ("s[k: 0..12] = 10^(k - 6)\n"
           "f = @[x: [13]] +[k: 0..12] (s[k] x[k] - 1)^2\n")
    p = sel.Program(src)
    w = p.run("f")
    x = np.asarray(p.eval("f"))
    assert np.allclose(x * 10.0 ** (np.arange(13) - 6.0), 1.0, atol=1e-9)
    assert float(w.objective) < 1e-18


def test_dividing_by_zero_is_a_value_and_not_a_python_error():
    assert math.isnan(float(value("z = 0 / 0\n", "z")))
    assert float(value("z = 1 / 0\n", "z")) == math.inf
    assert float(value("z = 0^(0 - 1)\n", "z")) == math.inf


def test_the_compiled_program_agrees(tmp_path):
    from sel.compiler import compile_source
    src = "s[k: 0..3] = 10^(k - 2)\nd = 2^70\n"
    out = tmp_path / "pow_c.py"
    out.write_text(compile_source(src, {}, name="pow_c"))
    spec = importlib.util.spec_from_file_location("pow_c", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ns = m.program()
    assert np.allclose(np.asarray(ns.s()), [0.01, 0.1, 1.0, 10.0], rtol=1e-15, atol=0)
    assert float(ns.d()) == 2.0 ** 70


# ---- an index's range decides (22 Dec 2026) ---------------------------------
# 2^k and k^3 over the same index used to differ in kind (real and whole) for
# a reason nobody writing them could see. The rule is one: whole where the
# exponent cannot be negative and the largest answer in the range is below 2^53.

def both(src, name):
    """The value as the interpreter and as the compiled program give it."""
    from sel import compiler
    g = {}
    exec(compiler.compile_source(src), g)
    v = getattr(g["program"](), name)
    return value(src, name), np.asarray(v() if callable(v) else v)


WHOLE = [("p[k: 0..4] = 2^k\n", [1, 2, 4, 8, 16]),
         ("p[k: 0..4] = 2^(k + 1)\n", [2, 4, 8, 16, 32]),
         ("p[k: 0..4] = k^3\n", [0, 1, 8, 27, 64]),
         ("p[k: 0..4] = (0 - 2)^k\n", [1, -2, 4, -8, 16]),
         ("n = 3\np[k: 0..4] = n^k\n", [1, 3, 9, 27, 81]),
         ("p[k: 0..52] = 2^k\n", [2 ** k for k in range(53)])]
REAL = [("p[k: 0..53] = 2^k\n", [2.0 ** k for k in range(54)]),      # 2^53 does not fit
        ("p[k: 0..300000] = k^3\n", None),                           # 2.7e16 does not fit
        ("p[k: 0..4] = 10^(k - 2)\n", [0.01, 0.1, 1.0, 10.0, 100.0]),
        ("p[k: 0..4] = 2.0^k\n", [1.0, 2.0, 4.0, 8.0, 16.0])]


def test_a_power_over_an_index_is_whole_where_its_range_fits():
    for src, want in WHOLE:
        for got in both(src, "p"):
            assert np.issubdtype(got.dtype, np.integer), src
            assert got.tolist() == want, src


def test_a_power_over_an_index_is_real_where_its_range_does_not_fit():
    for src, want in REAL:
        for got in both(src, "p"):
            assert np.issubdtype(got.dtype, np.floating), src
            if want is not None:
                assert np.allclose(got, want, rtol=1e-15, atol=0), src
    got = value("p[k: 0..300000] = k^3\nq = p[300000]\n", "q")
    assert float(got) == 300000.0 ** 3


def test_a_whole_power_of_an_index_can_index():
    for got in both("v[i: 0..40] = i\na[k: 0..4] = v[2^(k + 1)]\n", "a"):
        assert got.tolist() == [2, 4, 8, 16, 32]


def test_the_rule_holds_inside_an_objective():
    p = sel.Program("f = @[x: [4]] +[k: 0..3] (x[k] - 2^k)^2\n")
    assert p.run("f").converged
    assert np.allclose(np.asarray(p.eval("f")), [1, 2, 4, 8])
