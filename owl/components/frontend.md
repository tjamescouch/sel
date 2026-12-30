# frontend

lexes utf-8 `.sel` source in ascii and unicode spellings, parses statements and expressions into immutable syntax trees, and formats trees back to canonical minimal-parenthesis ascii or unicode.

## state

- frozen token and operator tables (`LANGUAGE.json` version 3): 9 keywords (`all`, `and`, `any`, `int`, `not`, `or`, `st`, `via`, `where`), word operators (`argmin`, `argmax`), bracket reductions (`min`, `max`, `sum`, `prod`, `softmin`, `softmax`), 31 Greek identifiers, Unicode operator aliases, and `$` escapes (`$a` for `all`, `$e` for `any`, `$int`, `$inf`, `$theta` and the other Greek names)
- immutable syntax tree nodes for definitions, parameterized modules, `via` strategies, type declarations, binders, lambdas, applications, indexing, derivatives, norms, and unknown parameters (`?w`)
- shipped mathematical prelude definitions (`acos`, `asin`, `clamp`, `cosh`, `cumsum`, `curl`, `diag`, `div`, `div3`, `dx`, `dy`, `eye`, `lap`, `lap3`, `outer`, `rngunit`, `roll`, `sinh`, `tan`, `trace`, `transpose`)

## capabilities

- tokenize `.sel` source while tracking horizontal whitespace glue so matrix-vector juxtaposition (`X w`), function calls (`f(x)` vs `f (x)`), indexing (`x[i]` vs `+ [i]`), and postfix derivatives (`f'(x)`) disambiguate deterministically
- continue a statement onto the next line when that line is indented, a bracket is open, or the line ends with a continuation operator or keyword
- bind, loosest first: `>>`, `&`, `or`, `and`, `not`, comparisons, `..`, `+ -`, `* /`, `.`, juxtaposition, `^`, postfix; `^` groups to the right, so `a/b c` is `a/(b c)` and `-x^2` is `-(x^2)`
- refuse chained comparisons and ranges (`a < b < c`) with `ParseError`
- refuse a `sum`, `prod` or `int` body that reaches across an unparenthesised `+` or `-`; the same body under a gradient binder parses with a `SelWarning`
- report every `LexError` and `ParseError` with its line, column and a caret
- parse top-level definitions, shape-parameterized modules, order-independent `where` blocks, `st` constraints, `via` solver pipelines, and scalar/tensor/tuple/domain-function types (`B`, `R`, `Z`, `0..L -> R`, `(0..1, 0..2) -> R`)
- parse continuous-time ODE and SDE trajectory selection primitives (`d/dt`, Itô drift-diffusion binders, and path-integral boundary constraints) [not-implemented: continuous-time dynamics are currently authored via explicit Chebyshev spectral collocation `disc u: cheb(N)` or discrete `s[t-1]` recurrences rather than first-class ODE/SDE trajectory binders]
- format any syntax tree to canonical ascii (`to_ascii`), mathematical unicode (`to_unicode`), or indented debug dump (`dump`)

## interfaces

exposes:
- `tokenize(source)` - returns token list or raises `LexError`
- `parse(source)` - returns statement list or raises `ParseError`
- `parse_expr(source)` - returns expression node or raises `ParseError`
- `to_ascii(nodes)` / `to_unicode(nodes)` / `dump(nodes)` - format syntax trees

## invariants

- `parse(to_ascii(parse(src))) == parse(src)` and `parse(to_unicode(parse(src))) == parse(src)` hold for every program that parses, checked on 10,000 random syntax trees per test run [partial: two shapes lose parentheses when printed: a negated product inside a norm in an exponent (`a^||-(10 y)||`), and a `via` option value that starts with a minus and is followed by another option (`start x: (-1) seeds 0..3`), which breaks the printed form of `examples/files/raytrace/raytrace.sel`]
- every Unicode operator or type spelling (`∑`, `∏`, `∇`, `λ`, `‖`, `→`, `ℝ`, `ℤ`, `𝔹`, `𝔼`, `∀`, `∃`, `∫`, `∞`, `≤`, `≥`, `≠`, `∼`, `·`, `×`) produces the identical syntax tree node as its ASCII spelling
- lexing, parsing, and printing never import `jax` or `scipy`
