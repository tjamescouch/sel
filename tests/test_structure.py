"""Targeted tests of the precedence and position rules in the spec."""
import pytest

from sel import ParseError, LexError, parse, parse_expr
from sel import nodes as N

n, num = N.Name, N.Num


def B(op, a, b):
    return N.BinOp(op, a, b)


# ------------------------------------------------------------ juxtaposition

def test_juxtaposition_is_left_associative():
    assert parse_expr("log D x") == N.App(N.App(n("log"), n("D")), n("x"))


def test_power_binds_tighter_than_juxtaposition():
    assert parse_expr("W x^2") == N.App(n("W"), B("^", n("x"), num("2")))


def test_juxtaposition_binds_tighter_than_division():
    assert parse_expr("a / 2 b") == B("/", n("a"), N.App(num("2"), n("b")))


def test_glued_paren_is_call_spaced_paren_is_application():
    assert parse_expr("f(x, y)") == N.Call(n("f"), (n("x"), n("y")))
    assert parse_expr("f (x, y)") == N.App(n("f"), N.Tup((n("x"), n("y"))))


def test_infix_minus_spacing():
    """Symmetric spacing (or none) is subtraction; spaced-then-glued is a
    juxtaposed negated operand: f -x applies f to (-x)."""
    assert parse_expr("f - x") == B("-", n("f"), n("x"))
    assert parse_expr("f-x") == B("-", n("f"), n("x"))
    assert parse_expr("f -x") == N.App(n("f"), N.Neg(n("x")))
    assert parse_expr("f (-x)") == N.App(n("f"), N.Neg(n("x")))
    # the operand is one juxtaposition operand: tight over names and postfix
    assert parse_expr("f -x y") == N.App(N.App(n("f"), N.Neg(n("x"))), n("y"))
    assert parse_expr("s[t-1]") == N.Index(n("s"), (B("-", n("t"), num("1")),))
    # prefix minus is untouched: it still covers the whole contraction
    assert parse_expr("-x^2") == N.Neg(B("^", n("x"), num("2")))


def test_unary_minus_covers_contraction():
    assert parse_expr("-Q[i] . K[j] / t") == B(
        "/", N.Neg(B(".", N.Index(n("Q"), (n("i"),)), N.Index(n("K"), (n("j"),)))), n("t"))


def test_contraction_is_looser_than_application():
    assert parse_expr("f x . f y") == B(".", N.App(n("f"), n("x")), N.App(n("f"), n("y")))


# ------------------------------------------------------------ norms

def test_scaled_norm():
    assert parse_expr("l ||w||^2") == N.App(n("l"), B("^", N.Norm(n("w")), num("2")))


def test_nested_norms():
    inner = N.App(N.Norm(n("b")), n("c"))
    assert parse_expr("||a + ||b|| c||") == N.Norm(B("+", n("a"), inner))


def test_norm_inside_brackets_inside_norm():
    assert parse_expr("||a (||b||)||") == N.Norm(N.App(n("a"), N.Norm(n("b"))))


def test_norm_subscript():
    assert parse_expr("||w||_1") == N.Norm(n("w"), "1")


def test_unclosed_norm_reports_where_it_opened():
    with pytest.raises(ParseError) as err:
        parse_expr("||x + y")
    assert "not closed" in str(err.value)
    assert err.value.tok.col == 1


# ------------------------------------------------------------ binders

def test_bare_argmin_over_whole_sum():
    e = parse_expr("@ a + b")
    assert e == N.Binder("argmin", (), B("+", n("a"), n("b")), bare=True)


def test_sum_glued_after_operand_is_juxtaposed():
    e = parse_expr("C +[i] f(i)")
    assert e == N.App(n("C"), N.Binder("sum", (N.BindVar("i"),), N.Call(n("f"), (n("i"),))))


def test_spaced_plus_is_addition():
    assert parse_expr("a + b") == B("+", n("a"), n("b"))


def test_sum_body_stops_at_comparison():
    e = parse_expr("+[j] P[i, j] = a[i]")
    assert isinstance(e, N.BinOp) and e.op == "="
    assert isinstance(e.left, N.Binder) and e.left.kind == "sum"


def test_st_attaches_to_nearest_selection_not_to_a_sum():
    e = parse_expr("@[u] +[t] f(t) st g(u) = 0")
    assert e.kind == "argmin" and len(e.constraints) == 1
    assert e.body.kind == "sum"


def test_gradient_binder_vs_derivative_then_index():
    assert parse_expr("'[w] L").kind == "grad"
    assert parse_expr("f'[0]") == N.Index(N.Deriv(n("f")), (num("0"),))
    assert parse_expr("u''(t)") == N.Call(N.Deriv(N.Deriv(n("u"))), (n("t"),))


def test_soft_selection_temperature():
    e = parse_expr("%[a; tau] -Q(s, a)")
    assert e.kind == "soft" and e.temp == n("tau")


def test_binder_forms():
    e = parse_expr("E[(x, y) ~ D, z ~ N, l >= 0, t: 0..10, u: R -> R, mu: [k, d]] L")
    assert e.binds == (
        N.BindDraw(("x", "y"), n("D"), True),
        N.BindDraw(("z",), n("N"), False),
        N.BindRel("l", ">=", num("0")),
        N.BindIn("t", B("..", num("0"), num("10"))),
        N.BindType("u", N.TFun(N.TBase("R"), N.TBase("R"))),
        N.BindType("mu", N.TShape((n("k"), n("d")))),
    )


def test_minmax_words_are_binders_only_when_glued():
    assert parse_expr("min(a, b)") == N.Call(n("min"), (n("a"), n("b")))
    assert parse_expr("min[c] f").kind == "min"
    assert parse_expr("argmin[x] f").kind == "argmin"


def test_E_is_reserved():
    with pytest.raises(ParseError):
        parse_expr("E + 1")


# ------------------------------------------------------------ statements

def test_module():
    (m,) = parse("lin(n, m) ? W[m, n], b[m] = \\x. W x + b")
    assert isinstance(m, N.Module)
    assert m.decls == (N.Decl("W", (n("m"), n("n"))), N.Decl("b", (n("m"),)))


def test_where_with_base_case_and_continuation():
    (d,) = parse("h = \\xs. s\n  where s[t] = f(s[t-1]), s[0] = 0")
    assert [w.name for w in d.where] == ["s", "s"]
    assert d.where[1].index == (num("0"),)


def test_strategy_line():
    (s,) = parse("osc via adam(1e-3, 2e4) disc u: mlp(2, 64) seeds 0..4")
    assert s.target == "osc"
    assert [(o.key, o.target) for o in s.options] == [("disc", "u"), ("seeds", None)]


def test_line_ending_in_operator_continues():
    assert len(parse("a = x +\ny\nb = 2")) == 2


def test_chained_comparison_is_an_error():
    with pytest.raises(ParseError):
        parse_expr("a < b < c")


# ------------------------------------------------------------ Unicode and escapes

def test_unicode_and_escapes_normalise():
    ascii_tree = parse_expr("E[x ~ D] '[theta] ||x - mu||")
    assert parse_expr("𝔼[x ∼ D] ∇[θ] ‖x - μ‖") == ascii_tree
    assert parse_expr("E[x ~ D] '[$theta] ||x - $mu||") == ascii_tree


def test_bad_character_is_a_lex_error():
    with pytest.raises(LexError):
        parse_expr("a # b")


# ------------------------------------------------------------ quantifier bodies

def test_all_any_bodies_take_in_comparisons():
    i = N.Index(n("y"), (n("i"),))
    assert parse_expr("all[i] y[i] > 0") == N.Binder("all", (N.BindVar("i"),), B(">", i, num("0")))
    assert parse_expr("all[i] y[i] > 0") == parse_expr("all[i] (y[i] > 0)")
    assert parse_expr("any[i] y[i] = 0") == N.Binder("any", (N.BindVar("i"),), B("=", i, num("0")))


def test_all_any_bodies_stop_before_logic_ops():
    e = parse_expr("all[i] y[i] > 0 and ok")
    assert isinstance(e, N.BinOp) and e.op == "and"
    assert isinstance(e.left, N.Binder) and e.left.kind == "all"


def test_other_binder_bodies_still_stop_before_comparisons():
    e = parse_expr("+[i] q[i] = 1")
    assert isinstance(e, N.BinOp) and e.op == "=" and isinstance(e.left, N.Binder)
    e = parse_expr("E[x ~ D] f x = 1")
    assert isinstance(e, N.BinOp) and e.op == "=" and isinstance(e.left, N.Binder)


def test_quantifier_as_comparison_operand_round_trips():
    from sel import parse_expr as pe, to_ascii, to_unicode
    for src in ("(all[i] y[i]) > 0", "all[i] y[i] > 0", "any[j] x[j] = 0 and ok"):
        tree = pe(src)
        assert pe(to_ascii(tree)) == tree
        assert pe(to_unicode(tree)) == tree
