# frontend

lexes utf-8 `.sel` source (ascii and unicode spellings), parses expressions and statements into immutable syntax nodes, and formats trees back to canonical minimal-parenthesis ascii or unicode.

## state

- frozen token and operator tables: keywords (`all`, `and`, `any`, `int`, `not`, `or`, `st`, `via`, `where`), word operators (`argmin`, `argmax`), bracket words (`min`, `max`, `sum`, `prod`, `softmin`, `softmax`), 31 greek identifiers, unicode operator/word aliases, and backslash escapes (`\a`, `\e`, `\inf`, `\int`)
- immutable syntax tree nodes (`Def`, `Module`, `Strategy`, `Option`, `TypeDecl`, `ExprStmt`, `Binder`, `Lambda`, `Call`, `App`, `Index`, `BinOp`, `Neg`, `Not`, `Deriv`, `Norm`, `Param`, `Vec`, `Tup`, `Num`, `Str`, `Name`, and type/bind nodes)
- shipped mathematical prelude definitions (`acos`, `asin`, `clamp`, `cosh`, `cumsum`, `curl`, `diag`, `div`, `div3`, `dx`, `dy`, `eye`, `lap`, `lap3`, `outer`, `rngunit`, `roll`, `sinh`, `tan`, `trace`, `transpose`)

## capabilities

- tokenize `.sel` text while recording horizontal whitespace glue so juxtaposition (`X w`), function application (`f(x)` vs `f (x)`), indexing (`x[i]` vs `+ [i]`), and postfix derivatives (`f'(x)`) disambiguate unambiguously
- continue incomplete lines automatically when a line ends with a continuation operator or keyword
- parse top-level definitions, parameterized modules with shape declarations, `where` blocks, `st` constraints, `via` solver strategy lines, and type declarations (`B`, `R`, `Z`, tensor shapes, tuples, and domain-annotated function types `0..L -> R`)
- print any syntax tree to canonical ascii (`to_ascii`), mathematical unicode (`to_unicode`), or indented debug structure (`dump`)

## interfaces

exposes:
- `tokenize(source)` - returns token stream or raises `LexError`
- `parse(source)` - returns list of statement nodes or raises `ParseError`
- `parse_expr(source)` - parses a single expression node or raises `ParseError`
- `to_ascii(nodes)` / `to_unicode(nodes)` / `dump(nodes)` - format syntax trees

## invariants

- `parse(to_ascii(parse(src))) == parse(src)` and `parse(to_unicode(parse(src))) == parse(src)` hold across 10,000 fuzzed syntax trees per test run
- every unicode spelling (`∑`, `∏`, `∇`, `λ`, `‖`, `→`, `ℝ`, `ℤ`, `𝔹`, `𝔼`, `∀`, `∃`, `∫`, `∞`, `≤`, `≥`, `≠`, `∼`, `·`, `×`) lowers to the identical syntax node as its ascii spelling
- tokenization and parsing never import the numerical runtime
