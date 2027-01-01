# SEL language guide

SEL (Selection Calculus) is a small language for writing optimization and
machine-learning programs the way they are written on paper. Tensors are
values, functions read like math, and `argmin` is one keystroke. A program
states **what** is chosen and what it should minimise; a separate `via` line
states **how** to solve it. It runs on JAX and compiles to standalone JAX.

```math
\mathrm{fit}=\arg\min_{w}\ \|y-Xw\|^2
```

```sel
fit = @ ||y - X ?w||^2            -- least squares: choose w to minimise the residual
fit via lbfgs                     -- optional: how to solve it
```

---

## 1. Install and run

```
pip install -e ".[test]"          # jax, numpy, scipy (+ pytest, pandas, pillow)
pytest -m "not network"           # offline test suite
python examples/files/hello/run.py      # hello world: Tiny Shakespeare
```

| Command | Does |
| --- | --- |
| `python -m sel` | REPL (`:tree`, `:ascii` toggle the display) |
| `python -m sel FILE` | check a file, print it in canonical ASCII (`--unicode`, `--tree`) |
| `sel run FILE [NAME] [--data D.npz] [--via "adam(0.01, 500)"] [--show-all]` | solve one selection, or all of them; `--show-all` also prints every other top-level tensor binding |
| `sel compile FILE -o OUT.py [--data D.npz] [--strict]` | compile to standalone JAX |

From Python:

```python
import sel
p = sel.load("model.sel", data={"X": X, "y": y})   # or sel.Program(source, data=...)
w = p.run("fit")                  # solve; returns a Witness
w["w"], w.objective               # solution values, objective
p.eval("X w")                     # evaluate any expression in the program
p["C"]                            # any definition's value
model = p.fn("model")             # a trained SEL function as a Python callable
p.run("fit", via="adam(0.01, 500) batch 64")   # try another solver without editing the file
```

`Program(source, data=None, seed=0, samples=64, base_dir=None)`; `load` sets
`base_dir` to the file's folder so relative paths in `text("...")` work.

---

## 2. Programs

A program is a list of statements, one per line.

```math
\begin{aligned}
f(x)&=x^2+1,\qquad g=x\mapsto x^2+1 \\
y_i&=\sum_j W_{ij}\,x_j+b_i \\
\mathrm{fit}&=\arg\min_{w}\ \|y-Xw\|^2,\qquad x\in\mathbb R^n
\end{aligned}
```

```sel
-- a comment runs to the end of the line
f(x)    = x^2 + 1                 -- a function
g       = \x. x^2 + 1             -- the same, as a lambda
y[i]    = W[i, j] x[j] + b[i]     -- a pointwise definition (Einstein sum over j)
fit     = @ ||y - X ?w||^2        -- a selection
fit via lbfgs                     -- a strategy for it
x : R[n]                          -- a type declaration (optional, documentation)
```

* **Definitions** are `name = expr`, `name(args) = expr` or `name[indices] = expr`.
* **Line continuation**: an indented line continues the statement above.
* **Order does not matter**: definitions are lazy and can refer to later ones.
* **Data** passed from Python (`data={"X": X}`) is just a name in scope.

### `where` blocks

Local definitions, after the expression. Separate them with commas or put one
per line.

A `where` after a binder body can use the binder's variables: a definition
that mentions a draw or an index is evaluated inside the binder, one that
does not stays outside (so the binder's own line, `x ~ D2` with
`where D2 = ...`, still works).

```math
\begin{aligned}
\mathrm{ppo}&=\arg\max\ \mathbb E_{(s,a,A)\sim\mathrm{buf}}\ \min\big(rA,\ \mathrm{clip}(r,1-e,1+e)\,A\big),\qquad r=\frac{\pi(s)_a}{\pi_{\mathrm{old}}(s)_a} \\
\mathrm{surrogate}(W,W_o,c)&=\sum_g\frac{\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1-e,1+e)\,A_g\big)}{G},\qquad s\sim\pi(W_o,c)^G \\
R_g&=r_{c,s_g},\qquad A_g=\frac{R_g-\mathrm{mean}(R)}{\mathrm{std}(R)+10^{-6}},\qquad \rho_g=\exp\big(\log p(W,c,s_g)-\log p(W_o,c,s_g)\big)
\end{aligned}
```

```sel
ppo = @+ E[(s, a, A) ~ buf] min(r A, clip(r, 1 - e, 1 + e) A)
        where r = pi(s)[a] / pold(s)[a]

surrogate(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = r[c, s[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))
```

---

## 3. Expressions

| Form | Meaning |
| --- | --- |
| `f x`, `f(x)`, `f(x, y)` | application; juxtaposition is application |
| `W x` | matrix × vector (a tensor applied to a tensor) |
| `f g` | composition, when both are functions |
| `p f` | a tensor juxtaposed with a function scales it: `p log p` = `p * log p` |
| `a . b` | contraction (dot product / tensor contraction) |
| `+ - * / ^` | arithmetic, elementwise; `^` is power |
| `-x` | negation; after an expression, `f -x` (glued) is `f (-x)` while `f - x` and `f-x` subtract |
| `T[i]`, `T[i, j]`, `T[0..9]`, `T[1..4, :]` | indexing; slices are **inclusive**, `:` keeps an axis whole (`u[1..N-1, :] - u[0..N-2, :]` is a forward difference, no matrices needed) |
| `\|\|x\|\|`, `\|\|x\|\|_1` | norm (2-norm by default), subscripted norm |
| `\x. body`, `\x y. body` | lambda |
| `(a, b)` | tuple |
| `[1, 2, 3]`, `[[1, 2], [3, 4]]` | inline tensor literal |
| `= != < <= > >=` | comparisons; in an expression `=` is equality |
| `and or not` | logic |
| `f >> g` | pipeline: `g` after `f` |
| `f & g` | fan-out: `x -> (f x, g x)` |
| `f ** n` | n fresh copies of `f` (own parameters each), composed |
| `"text"` | a string (file names) |
| `a..b` | an inclusive integer range |

### Index notation

Indices that appear on the right but not the left are summed (Einstein
convention). Index ranges are inferred from the axes they index.

```math
C_{ik}=\sum_j A_{ij}B_{jk},\qquad y_i=\sum_j W_{ij}\,x_j+b_i
```

```sel
C[i, k] = A[i, j] B[j, k]         -- matrix product
y[i]    = W[i, j] x[j] + b[i]     -- affine map
```

### Recurrences

A definition indexed by itself is a recurrence; base cases are separate
statements (or comma-separated inside `where`). It runs as `lax.scan`. A lag
of `k` needs `k` base cases.

```math
\begin{aligned}
s_t&=s_{t-1}+y_t,\qquad s_0=0 \\
\mathrm{rnn}:\ s_t&=\tanh\big(W_h\,s_{t-1}+W_x\,x_t\big),\qquad s_0=0,\qquad W_h\in\mathbb R^{h\times h},\ W_x\in\mathbb R^{h\times n}
\end{aligned}
```

```sel
s[t] = s[t-1] + y[t]
s[0] = 0

rnn(n, h) ? Wh[h, h], Wx[h, n] = \xs. s
  where s[t] = tanh(Wh s[t-1] + Wx xs[t]),  s[0] = 0
```

Offsets (`x[t+1]`, `s[t-1]`) narrow an index's range to where they are defined.

An index past the end is an error, and so is a slice that runs past either
wall (`v[-3..-1]` means the last three entries). This holds for a *computed*
index too (`v[2 i]`, `v[idx[i]]`), compiled or not. It holds inside
`select(c, a, b)`, which evaluates both sides: to stop at the end, say so in
the subscript, `v[clip(i + 1, 0, len(v) - 1)]`. A solve checks the subscripts
at its answer, because the ones that depend on an unknown move on the way.

A recurrence (or pointwise definition) that indexes no tensor gives its range
explicitly, the same `i: a..b` form reductions use -- no dummy tensor of zeros:

```math
\begin{aligned}
W_k&=W_{k-1}-\mathit{lr}\ \mathrm{ns}(m_{k-1}),\qquad k=0,\dots,K \\
e_t&=(1+\mathit{be}-\mathit{al}\,l)\,e_{t-1}-\mathit{be}\,e_{t-2},\qquad t=0,\dots,T
\end{aligned}
```

```sel
W[k: 0..K] = W[k-1] - lr ns(m[k-1])
e[t: 0..T] = (1 + be - al l) e[t-1] - be e[t-2]
```

The range is inclusive (`0..K` is K+1 steps) and starts at 0. If the equation
also indexes a schedule, the explicit range must fit inside it.

Mutually recursive recurrences unroll together as one scan, as long as each
reads the others only at earlier steps (`om[t-1]`, not `om[t]`):

```math
\begin{aligned}
\theta_t&=\theta_{t-1}+\Delta t\,\omega_{t-1} \\
\omega_t&=\omega_{t-1}+\Delta t\,\big(-9.81\sin\theta_{t-1}+u_{t-1}\big),\qquad \theta_0=\omega_0=0
\end{aligned}
```

```sel
th[t] = th[t-1] + dt * om[t-1]
om[t] = om[t-1] + dt * (-9.81 * sin(th[t-1]) + u[t-1])
th[0] = 0,  om[0] = 0
```

---

## 4. Binders

A binder names variables and takes everything to its right as its body.

| ASCII | Word form | Unicode | Meaning |
| --- | --- | --- | --- |
| `@ body`, `@[x] body` | `argmin` | | the x minimising body (a selection) |
| `@+ body`, `@+[x] body` | `argmax` | | the x maximising body |
| `_[c] body` | `min[c]` | | min over c (the value, not the argument) |
| `^[c] body` | `max[c]` | | max over c |
| `+[i] body` | `sum[i]` | `Σ` `∑` | sum over i |
| `*[i] body` | `prod[i]` | `∏` | product over i |
| `lse[i] body` | `logsumexp[i]` | | log Σ exp(body), max-shifted (never overflows) |
| `%[a] body`, `%[a; t] body` | `softmin[a; t]` | | distribution over a, ∝ exp(−body / t) |
| `softmax[a] body`, `softmax[a; t] body` | | | distribution over a, ∝ exp(+body / t) — sugar for `%[a] -body` |
| `E[x ~ D] body` | | `𝔼` | expectation; several draws: `E[(x, y) ~ D, z ~ N]` |
| `'[w] body` | | `∇` | gradient of body with respect to w |
| `int[t: a..b] body` | `$int` | `∫` | integral over t; `int[x: a..b, y: c..d]` integrates over the rectangle. Gauss–Legendre quadrature on a finite interval: 64 points in one dimension, 32 per axis on a box, unless `quad N` says otherwise |
| `all[i] body` | `$a` | `∀` | for all i |
| `any[i] body` | `$e` | `∃` | there exists i |

**Bodies stop before comparisons** — which is why a constraint like
`st +[i] q[i] = 1` needs no parentheses. The exception is `all` and `any`,
whose bodies take the comparison in: `all[i] y[i] > 0` means
`all[i] (y[i] > 0)`, since that is what a quantifier body almost always is.

`min`, `max`, `sum`, `prod`, `softmin`, `softmax` are binders only when glued
to `[`; `min(a, b)` is the ordinary function.

An index usually gets its range from what it indexes; an explicit, inclusive
range works when it indexes nothing: `+[j: 0..9] f(j)`. A sum, product or
integral whose body would reach across a top-level `+` or `-` is an error:
write `+[i] (f(i) + g(i))` to reduce over the whole sum, or
`(+[i] f(i)) + g` to stop the reduction first. The reason is the quiet
trap the greedy body set: a penalty written after the sum was summed once
per index (or integrated over the domain), and the solve still said
"converged". `E`, `min`, `max`, `softmin` and `lse` keep their greedy
bodies -- a trailing term that never mentions the index commutes out of
them exactly (E[f + c] = E[f] + c, min(f + c) = min f + c), so no quiet
change of meaning is possible -- unless a sum, product or integral is
wrapped around them: `+[i] _[j] f(i,j) + c` would sum the swallowed `c`
once per `i`, so a sum whose body ends in a greedy reduction over an
unparenthesized additive is an error too; parenthesize the inner body,
or keep the trailing term outside. A later release may let the sum family
stop at a top-level additive; today's mandatory parentheses mean the same thing
under both rules.

### Softmin distributions

`%[a] e` is a distribution, so it can be sampled, averaged over, applied, or
logged:

```math
\begin{aligned}
\pi(W,c)_a&=\frac{e^{W_{ca}}}{\sum_{a'}e^{W_{ca'}}},\qquad \log p(W,c,a)=\log\pi(W,c)_a \\
\mathrm{attn}(Q,K,V)_i&=\sum_j\frac{e^{Q_i\cdot K_j/\sqrt4}}{\sum_{j'}e^{Q_i\cdot K_{j'}/\sqrt4}}\,V_j
\end{aligned}
```

```sel
pi(W, c)      = %[a] -W[c, a]                 -- a softmax policy over answers a
logp(W, c, a) = log pi(W, c) a                -- log-probability of a
attn(Q, K, V)[i] = E[j ~ %[j; sqrt(4)] -Q[i] . K[j]] V[j]   -- attention
```

`softmax[a] W[c, a]` is the same policy with no sign to flip — it is sugar
for `%[a] -W[c, a]`, and that softmin form is what the printer emits.

---

## 5. Selections

A selection is a value: the solution of an optimisation problem. It is solved
lazily, the first time its value is needed.

### Decision variables

| Form | Meaning |
| --- | --- |
| `@ ... ?w ...` | `?w` marks an unknown inline; later uses are plain `w` |
| `@[w] body` | unknown `w`, shape inferred from use |
| `@[mu: [k, d]] body` | unknown with an explicit shape |
| `@[l >= 0] body` | a bound on the unknown |
| `@[p: [3] >= 0] body` | a shaped unknown with an elementwise bound |
| `@[u: R -> R] body` | the unknown is a function (needs a `disc` strategy); its domain is the first integral's limits, or [-1, 1] when there is none |
| `@[u: 0..L -> R] body` | a function on 0..L: the domain is in the type, and wins over any integral's limits. The ends are any constant expression |
| `@[u: (0..1, 0..2) -> R] body` | the same for several variables: give every variable a range or none |
| `@[u: (R, R) -> R] body` | the unknown is a function of two variables (a surface; `disc u: cheb(n, m)`) |
| `@[u: (R, R, R) -> R] body` | any number of variables: a tensor-product Chebyshev series; three or more need an explicit `disc u: cheb(n1, ..., nd)` |
| `@[u: (R, R) -> R[2]] body` | a vector-valued unknown: one series per component (velocity and displacement fields) |
| `@[u: [H, 1], x: [H+1, 2]] body` | several unknowns |
| `@[gen] body` | the unknown is a module's parameters |

**Shape inference.** `?w` starts shapeless; the first operation that pairs it
with a tensor fixes its shape (`X ?w` gives `w` the length of `X`'s rows).

### Constraints

`st` takes a comma-separated list of equalities and inequalities. A constraint
with free indices holds for every index value; a constraint with free
*continuous* variables (`st div(u)(x, y) = 0`) holds at Gauss collocation
points over the function unknown's domain. A name runs over the axis of the
argument it is written in (`y` in `u(0, y) = 0` runs over the second), and
names never written as an argument take the remaining axes in sorted order.
Solved by an augmented Lagrangian.

```math
\begin{aligned}
\mathrm{proj}&=\arg\min_{x}\ \|x-p\|^2\quad\text{s.t.}\quad Ax\le b,\ x\ge 0 \\
\mathrm{osc}&=\arg\min_{u}\ \int_0^{10}\big(u''(t)+c\,u'(t)+k\,u(t)\big)^2\,dt\quad\text{s.t.}\quad u(0)=1,\ u'(0)=0 \\
\mathrm{mpc2}&=\arg\min_{u,x}\ \sum_t\big(\|x_{t+1}\|^2+0.1\,\|u_t\|^2\big)\quad\text{s.t.}\quad x_{t+1}=A_m x_t+B_m u_t,\ x_0=x^0
\end{aligned}
```

```sel
proj = @[x] ||x - p||^2 st A x <= b, x >= 0

osc  = @[u: R -> R] int[t: 0..10] (u''(t) + c u'(t) + k u(t))^2
         st  u(0) = 1, u'(0) = 0

mpc2 = @[u: [H, 1], x: [H+1, 2]] +[t] (||x[t+1]||^2 + 0.1 ||u[t]||^2)
         st  x[t+1] = Am x[t] + Bm u[t],  x[0] = x0
```

Inside a call or tuple, parenthesise a constrained selection:
`f((@ x st a), b)`, because `st` takes every following comma item.

### Nested selections

A selection can appear inside another. Gradients pass through the inner one
by implicit differentiation -- including through smooth equality constraints
(boundary conditions, dynamics), via the KKT system. Inequality constraints
on an inner selection still need a derivative-free outer solver.

```math
\begin{aligned}
R(\lambda)&=\arg\min_{w}\ \|y-Xw\|^2+\lambda\|w\|^2,\qquad \mathrm{tune}=\arg\min_{\lambda\ge0}\ \|y_v-X_vR(\lambda)\|^2 \\
\mathrm{adapt}(\theta,T)&=\arg\min_{p}\ L(T,p)+\frac{\|p-\theta\|^2}{2\cdot0.25},\qquad \mathrm{meta}=\arg\min_{\theta}\ \mathbb E_{T\sim\mathrm{tasks}}\ L\big(T,\mathrm{adapt}(\theta,T)\big)
\end{aligned}
```

```sel
R(l)  = @ ||y - X ?w||^2 + l ||w||^2          -- ridge, for a given penalty
tune  = @[l >= 0] ||yv - Xv R(l)||^2           -- penalty chosen on validation data

adapt(th, T) = @ L(T, ?p) + ||p - th||^2 / (2 * 0.25)
meta         = @ E[T ~ tasks] L(T, adapt(?th, T))   -- implicit MAML
```

### Games

Mix a min and a max binder for a saddle point, solved by gradient
descent–ascent:

```math
\begin{aligned}
\mathrm{game}&:\ \min_{x\in\mathbb R^3}\ \max_{y\in\mathbb R^2}\ \tfrac12\|x\|^2+x\cdot(B_g\,y)-\tfrac12\|y\|^2 \\
\mathrm{gan}&:\ \min_{\mathrm{gen}}\ \max_{\mathrm{disc}}\ \mathbb E_{x\sim\mathrm{real}}\log\mathrm{disc}(x)+\mathbb E_{z\sim\mathcal N}\log\big(1-\mathrm{disc}(\mathrm{gen}(z))\big)
\end{aligned}
```

```sel
game = @[x: [3]] ^[y: [2]] ||x||^2 / 2 + x . (Bg y) - ||y||^2 / 2
gan  = @[gen] ^[disc] E[x ~ real] log disc x + E[z ~ N] log(1 - disc(gen z))
```

### Iterated selections

A recurrence whose step is a selection: GRPO, PPO, proximal point, EM. Each
step runs its strategy warm-started from the previous iterate; the whole loop
compiles to one `lax.scan`.

```math
\theta_k=\arg\max_{W\in\mathbb R^{C\times K}}\ \mathbb E_{c\sim\mathrm{prompts}}\Big[\mathrm{surrogate}(W,\theta_{k-1},c)-b\,\mathrm{kl}(W,c)\Big],\qquad \theta_0=W_0,\qquad \mathrm{curve}_k=\mathrm{score}(\theta_k)
```

```sel
th[k] = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0] = W0
th via adam(0.05, 4) iterations 40
curve[k] = score(th[k])
```

An explicit range on the recurrence (`th[k: 0..40] = ...`) replaces the
`iterations` option. `samples S` on the via line holds inside the scan, which
is what keeps a multi-draw expectation's memory bounded.

---

## 6. Modules (layers with parameters)

`name(args) ? params = body` declares a constructor. Each call makes fresh
parameters (normal init scaled by 1/sqrt(fan-in) for matrices, zeros for
vectors), drawn at instantiation in declaration order -- so the random stream
does not depend on how the body happens to read them.

```math
\begin{aligned}
\mathrm{lin}(n,m)&:\ x\mapsto Wx+b,\quad W\in\mathbb R^{m\times n},\ b\in\mathbb R^m\qquad \mathrm{embed}(v,d):\ x\mapsto E_x,\quad E\in\mathbb R^{v\times d} \\
\mathrm{mlp}(n,h,m)&=\mathrm{lin}(h,m)\circ\tanh\circ\mathrm{lin}(n,h),\qquad \mathrm{res}(f):\ x\mapsto x+f(x) \\
\mathrm{net}&=\mathrm{lin}(256,65)\circ\tanh\circ\mathrm{lin}(128,256)\circ\mathrm{flat}\circ\mathrm{embed}(65,16) \\
\mathrm{tower}&=f_{12}\circ\cdots\circ f_1,\qquad f_i=\mathrm{res}\big(\mathrm{mlp}(d,4d,d)\circ\mathrm{norm}\big)\ \text{, each with its own parameters} \\
\mathrm{clf}&=\arg\min\ \mathbb E_{(x,y)\sim D}\ \mathrm{xent}\big(\mathrm{net}(x),y\big)
\end{aligned}
```

```sel
lin(n, m) ? W[m, n], b[m] = \x. W x + b
embed(v, d) ? Em[v, d]    = \x. Em[x]
mlp(n, h, m) = lin(n, h) >> tanh >> lin(h, m)
res(f)       = \x. x + f x

net   = embed(65, 16) >> flat >> lin(128, 256) >> tanh >> lin(256, 65)
tower = res(norm >> mlp(d, 4*d, d)) ** 12      -- 12 independent residual blocks
clf   = @ E[(x, y) ~ D] xent(net x, y)          -- the selection trains every module inside
```

Two combinators lift single-vector modules to sequences:

- `map(f)` applies `f` to every row (the leading axis), so a per-token layer
  needs no index boilerplate: `out(dm, v) ? Wo[v, dm] = map(\x. Wo norm(x))`,
  or `ffn(dm, dh) ? ... = map(\x. x + W2 relu(W1 x + b1) + b2)`.
- `par(n, f)` makes n **fresh** copies of `f` (new parameters each, like
  `f ** n`), applies them all to the same input and concatenates the results
  on the last axis -- multi-head attention in one line:
  `mha(dm, dk, h) = par(h, head(dm, dk)) >> lin(h * dm, dm)`.

Bind a module pipeline to a name (`net = ...`) before using it in an
objective; a constructor called inline in the objective body makes fresh
parameters on every evaluation, which the selection cannot train.

---

## 7. Data and distributions

### Loading data

Strings name files, relative to the program file.

| Call | Gives |
| --- | --- |
| `corpus("tinyshakespeare")` | a standard corpus, downloaded once to `$SEL_CACHE` (default `~/.cache/sel`), SHA-256 checked |
| `corpus("tinystories")` | 22.5 MB of TinyStories (Eldan & Li): simple stories small models learn coherent English from |
| `text("file.txt")`, `text("file.txt", "word")` | a character (or word) corpus |
| `vocab(C)` | vocabulary size |
| `windows(C, n)` | rows `(x, y)`: n tokens and the same window one step on |
| `images("folder", size)` | rows `(x, y)`: pixels in [0, 1]; subfolders are classes |
| `csv("t.csv")` | a numeric table; text columns become category codes |
| `npz("a.npz", "X")` | an array from an `.npz` file |
| `data(X, Y)` | a data set from arrays (rows are samples) |
| `train(D, 0.9)`, `test(D, 0.9)` | deterministic split: a seeded shuffle, 90% / the rest; windowed text splits contiguously, dropping straddling windows, so no test target was trained on |
| `inputs(D)`, `targets(D)`, `rows(D)`, `classes(D)`, `column(T, j)` | parts of a data set |

### Expectations

`E[x ~ D] body` averages over:

* a **data set**: every row (or a minibatch, with `batch B`)
* a **distribution**: `N` (standard normal, shape inferred from use),
  `N(mu, s)`, `U(a, b)` (integers: exact discrete uniform)
* a **softmin** `%[a] ...` or anything discrete: an exact sum

```math
\begin{aligned}
\mathrm{clf}&=\arg\min\ \mathbb E_{(x,y)\sim D}\ \mathrm{xent}\big(\mathrm{net}(x),y\big) \\
\mathrm{ml}&=\arg\min_{\mu,\,\mathit{ls}\,\in\mathbb R^2}\ -\mathbb E_{x\sim G_2}\ \log\mathcal N\big(x;\ \mu,\ e^{\mathit{ls}}\big) \\
\mathrm{vae}&=\arg\max\ \mathbb E_{x\sim\mathrm{data}}\Big[\mathbb E_{z\sim\mathrm{enc}(x)}\log\mathrm{dec}(z)(x)-\mathrm{KL}\big(\mathrm{enc}(x)\,\|\,\mathcal N\big)\Big] \\
\mathrm{ddpm}&=\arg\min\ \mathbb E_{x\sim\mathrm{data},\ t\sim U(1,T),\ n\sim\mathcal N}\ \big\|n-\epsilon\big(\sqrt{a_t}\,x+\sqrt{1-a_t}\,n,\ t\big)\big\|^2
\end{aligned}
```

```sel
clf  = @ E[(x, y) ~ D] xent(net x, y)
ml   = @[mu: [2], ls: [2]] -E[x ~ G2] log N(mu, exp(ls)) x
vae  = @+ E[x ~ data] E[z ~ enc x] log (dec z) x - KL(enc x, N)
ddpm = @ E[x ~ data, t ~ U(1, T), n ~ N] ||n - eps(sqrt(a[t]) x + sqrt(1 - a[t]) n, t)||^2
```

Continuous draws are reparameterised, so gradients flow through samples.
Deterministic solvers see fixed noise (`samples` draws per expectation, set
with `Program(..., samples=S)` or the `samples S` option); stochastic solvers
draw fresh noise every step. The exception is `draw(P, G)`: its samples are
fixed within one solver run and vary only by context (data row, outer
iteration), so the inner steps of an iterated selection all see the same
draws — what an on-policy method such as GRPO wants. Separate call sites are
independent, and so are two calls of one helper and the rows of an indexed
definition (`S[r] = draw(P, G) ...`): each folds its call site and row index
into the key. To share one sample set, bind it to a name and reuse the name.

| Distribution helper | Meaning |
| --- | --- |
| `log D x` | log-density of `D` at `x` |
| `D x` | density / probability of `x` |
| `draw(P, G)` | G samples from a discrete distribution |
| `KL(p, q)` | KL divergence (closed form for normals) |

Large data sets (over 65,536 rows) are averaged in chunks with activations
recomputed in the backward pass, so memory stays bounded.

---

## 8. Strategies: `via`

A strategy line chooses the solver, separately from the model. It can also be
given from Python or the command line (`p.run("fit", via="...")`).

```sel
fit  via adam(0.05, 3000) batch 1024
km   via lbfgs seeds 0..9
osc  via lsq disc u: cheb(32)
tune via grid(logspace(-4, 2, 30))
th   via adam(0.05, 4) iterations 40
```

| Solver | Use |
| --- | --- |
| `newton` (alias `lsq`) | small smooth problems; exact; `newton(80)` caps its iterations (`lbfgs(n)` likewise) |
| `lbfgs` | larger smooth problems, networks with full-batch data |
| `adam(lr, steps)` | stochastic: fresh noise and minibatches every step |
| `sgd(lr, steps)` | stochastic |
| `gda(lr, steps)` | games (default for min-max) |
| `extragradient(lr, steps)` | smooth deterministic games; stops early at a stationary point |
| `grid(values)` | one scalar unknown, over a list of values |
| `nelder` | derivative-free (Nelder–Mead) |
| `rule(step)` | your own first-order optimizer, written in SEL (see "Step rules" below) |
| `eigen` | ground states: `@[v] quadratic(v) st quadratic_norm(v) = 1` (plus homogeneous linear equalities, e.g. orthogonality to an earlier state) is solved as the generalized eigenproblem it is — the **global** discrete optimum, no start, no iteration; any other shape is refused with the reason. A direction the norm misses to rounding is minimised over; a nearly-null direction whose elimination would collapse is dropped instead, and reported |
| `root` | equations, not a minimum: `@[x] 0 st f(x) = 0` is solved for a point where every equality holds, by damped Gauss-Newton on the residual. `root(60)` caps its steps (default 100). The witness says `a root` when every equation is within 1e-6, adds `the root is not isolated` when there are fewer independent equations than unknowns, and otherwise is not converged: `not a root: the closest point, largest residual ...`. A function unknown has more equations than coefficients (one per collocation point, plus its boundary conditions), so a good answer can leave a small residual and read not converged; more coefficients shrink it. Refuses an objective that is not constant, inequalities, and compiling. Write the domain in the type (`u: 0..3 -> R`): with `R -> R` and no integral the equations hold on [-1, 1] only |
| `a >> b` | chained: each solver starts where the last stopped — `via adam(0.05, 500) >> newton` turns a step budget into a convergence certificate, `via lbfgs(100) >> newton` crosses a hard landscape then polishes; stages come from `adam`, `sgd`, `lbfgs`, `newton` |

| Option | Meaning |
| --- | --- |
| `batch B` | minibatches of B rows from every data set (stochastic solvers) |
| `seeds a..b` | restart from each seed, keep the best; the witness reports the spread |
| `disc u: cheb(n)` | discretise a function unknown with n Chebyshev coefficients; `cheb(n1, ..., nd)` for a d-variable unknown (required for d >= 3) |
| `samples S` | draws per expectation of a continuous distribution (holds inside iterated selections too) |
| `quad N` | Gauss–Legendre points per integral axis (default 64 in one dimension, 32 on a box); a whole number ≥ 1 |
| `iterations N` | number of steps of an iterated selection (or give the recurrence an explicit range, `th[k: 0..N]`) |
| `steps N` | step count of a step rule (`via rule(step) steps 500`); adam and sgd take theirs as a second argument |
| `start v0` / `start a: a0, b: b0` | start the solve from an explicit point (continuation, comparing solvers, leaving a symmetric saddle); also from Python, `p.run("fit", start={"a": a0})`. Module parameters go by their qualified names (`start={"attn0.Wq": ...}`), so a witness's saved values resume training in a fresh process: `start={k: np.asarray(v) for k, v in w.values.items() if "." in k}`. A solved function unknown hands its basis coefficients to the next run with `w["u"].coefficients` — the staging idiom for a hard landscape: a robust solver first, then `newton` from its iterate for the certificate |
| `warmup W` | linear learning-rate warmup over the first W steps (adam, sgd) |
| `decay cosine` | cosine-decay the learning rate to 0 after warmup (adam, sgd) |
| `measure N` | stochastic witnesses measure the final objective and gradient norm on N fixed sampled rows instead of the full data -- the big time saver on large data sets; evaluated in chunks, so memory stays bounded for any N |

### Step rules: optimizers written in SEL

An optimizer that lives in the training procedure is a SEL function from
`(x, gradient, state...)` to `(x', state'...)`:

```math
(W,\ m)\ \leftarrow\ \big(W-\mathit{lr}\ \mathrm{ns}(\mu m+g),\ \ \mu m+g\big)\qquad\text{each step, with } g \text{ the gradient at } W
```

```sel
step(W, g, m) = (W - lr ns(mu m + g), mu m + g)      -- Muon, with ns in SEL
fit via rule(step) steps 500 batch 1024
```

The runtime keeps everything else: the gradient of the (minibatched)
objective, fresh noise each step, the augmented Lagrangian for constraints,
the witness, and the compile path. A rule also drives an iterated selection
(`th via rule(step) steps 50 iterations 30`).

* The rule is applied to **every decision tensor separately**, so `W` is the
  actual matrix (a momentum of a weight matrix orthogonalises as a matrix,
  not as a slice of a flat vector).
* Each extra parameter after `(x, g)` is a **state tensor**, carried per
  decision tensor, starting at zeros, keeping its tensor's shape. A stateless
  rule `step(x, g) = x - lr g` returns just `x'`.
* Learning rates and schedules are program values: write them into the rule
  (carry a step counter as a state, `t + 1`, if the schedule needs one).
  `warmup`/`decay` apply to adam and sgd only.
* A rule with sgd's equations reproduces `via sgd` exactly, minibatch keys
  included, so a hand-written optimizer can be checked against a built-in one
  before it diverges from it.

When every constraint is a simple bound (`x >= 0`, `p[i] <= 1`), `lbfgs`
hands them to L-BFGS-B as box bounds instead of the augmented-Lagrangian
outer loop.

**Defaults** with no `via`: Newton for small smooth problems; above 400
unknowns, Newton when the objective is quadratic (constant Hessian, tested at
two points -- one exact step), otherwise L-BFGS; Newton above 400 unknowns is
matrix-free (conjugate gradients on Hessian-vector products); L-BFGS for
networks; grid or Nelder–Mead when the objective
contains a constrained inner selection; gradient descent–ascent for games.

**Start-up.** Most of a short run is JAX compiling the program. Set
`SEL_CACHE=<directory>` and the compiled code is kept there: a later run of
the same program on the same machine reads it back instead of compiling
again, and gives the same numbers to the bit. The transformer example takes
1.8 s the first time and 0.9 s after. Off by default; a compiled program
(`sel compile`) honours it too. The directory grows by about half a megabyte
per program and is safe to delete.

**Precision.** SEL computes in float64. Set the environment variable
`SEL_F32=1` (or `true`) for single precision -- half the memory, faster on CPUs, 2-30x
faster on GPUs; results then match the double-precision run to about 1e-6
rather than machine precision. The contract is openly relaxed, never
silently broken: every witness stamps its precision (`via lbfgs
[float32]`), solvers are judged by float32 tolerances (so a good solution
is not declared NOT-converged for missing a float64 bar -- deterministic
solvers work fine), and the curvature verdict is not attempted, since its
differencing floors mean nothing at single precision: an unconstrained
float32 witness says the saddle check did not run, and is not `certified`. The float64
differential guarantees in the test suite apply to float64 runs only.

One program can choose for itself, whatever the process uses: `dtype: f32`
in its config (the sidecar below, or `config={"dtype": "f32"}`). Adding
`certify: f64` solves in float32 and then judges the returned point once in
float64: objective, gradient, constraint violation, slackness and curvature,
without moving the point. The witness says `solved in f32, certified in
f64`, or `measured in f64` when the point does not pass. Expect the second
often: the float64 bar (a gradient of 1e-6) sits near what float32 can
reach, and it is not lowered for the occasion. The numbers are float64
numbers either way, and the answer is a good place to finish from:

```python
w = sel.Program(src, data, config={"dtype": "f32", "certify": "f64"}).run("fit")
if not w.certified:
    w = sel.Program(src, data).run("fit", start={"w": w["w"]})
```

Both precisions must accept a point for it to be certified. Solvers without
a gradient test at the answer (`grid`, `nelder`, `eigen`, min-max games)
refuse `certify`, and compiled programs refuse both keys.

**Looking around an answer.** `w.problem` is the problem the witness was
judged on. `q = w.problem`, then `q.point` and `q.names` are the answer as one
flat vector and what each entry is; `q.objective(X)`, `q.constraints(X)` and
`q.violation(X)` take one point or an array of them; `q.curvature()` gives the
second derivative along orthogonal directions the constraints allow, smallest
first, negative meaning a saddle; `q.residuals()` lists the squared differences
in the objective, unsquared, at the answer, with one entry for each call of a
helper. It finds a difference written inside the square or given a name
(`||r||^2 where r = y - X w`), not one passed to a helper as an argument. A `via eigen` witness also has
`w.spectrum`, every eigenvalue of the discrete problem in the objective's
units. Nothing here moves the answer.

**Memory.** Expectations over large data sets are evaluated in chunks of
`SEL_CHUNK` rows (default 4096) with activations recomputed in the backward
pass. Peak memory is one chunk's backward pass, so for a big model on a
small machine, lower it: `SEL_CHUNK=512` cut a transformer's peak from 12 GB
to 3.5 GB at no measurable time cost. The result is identical either way.

---

### The sidecar config: `prog.sel.yaml`

For lasting codebases, solver settings can live next to the program instead
of inside it. `sel.load("prog.sel")` picks up a `prog.sel.yaml` beside the
file automatically; the program itself never references it, so the `.sel`
file stays pure. The sidecar binds to the program's structure by name:

```yaml
# prog.sel.yaml -- how to solve, never what to solve
fit:
  via: adam(1e-3, 500) batch 64 measure 1024
seed: 0
chunk: 128        # rows per chunk when averaging large data sets (SEL_CHUNK's scope-limited twin)
```

Precedence, each level beating the ones below: `run(name, via="...")` in the
call; the sidecar; the program's own via line; solver defaults. A witness
solved from the sidecar says so (`via lbfgs (strategy from prog.sel.yaml)`),
so a result always names the layer that decided it.

Naming a selection the program does not have is a hard error listing the
program's selections -- config drift breaks loudly, never silently. The
program-wide settings are `seed`, `chunk`, `dtype` and `certify` (see
Precision above). `python -m sel config prog.sel --write` extracts
a scaffold from the program's own via lines, so a sidecar is born matching
the file; moving a program to config-style is that command plus deleting the
via lines. The file is read by a strict YAML subset (full-line comments,
`key: value`, one nesting level) and needs no YAML library; every sidecar is
ordinary YAML. From Python: `sel.load(path, config=False)` ignores a
sidecar, `config="other.yaml"` or `config={...}` supplies one, and
`sel.Program(src, config={...})` works without files.

## 9. Witnesses

`run` returns a witness: the solution plus evidence of how far to trust it.

```
argmin km: objective 12.5351 via lbfgs
  converged in 9 iterations, gradient norm 1.46e-08
  10 starts: objectives 12.5351 .. 487.563 (DISAGREE)
  mu = [[-0.05, 4.00], [3.85, -0.07], [-0.01, -0.05]]
  note: the objective is not smooth (min[...]), so the gradient test of
        convergence is unreliable -- check the solution directly
```

A solved function unknown is called like a function: `w["v"](0.5, 0.5, 0.5)`.
To evaluate it on a grid, pass **broadcast axes** -- `v(x[:, None, None],
y[None, :, None], z[None, None, :])` -- or `np.meshgrid` arrays (detected):
both take the separable Chebyshev path (milliseconds, no extra memory).
Flattened point lists are for genuinely scattered points and evaluate in
bounded-memory blocks. A `where`-definition is read with `w.fn("psi")`, and
`w.fn(name, grid=True)` broadcasts any SEL function elementwise over arrays.

Stochastic runs report a step budget ("ran 3000 steps"), with the objective
and gradient norm measured on the full data.

For smooth unconstrained problems up to 2048 unknowns, the witness checks the Hessian's eigenvalues at the solution and says what it
found: a **strict local minimum** (positive definite), a **flat direction**
(singular -- the minimiser is not unique, or the test is inconclusive; where a
lower point then lies next to it, as for x^3 at 0, the run is NOT converged),
or a **saddle point** -- which is reported as NOT converged, with the
advice to try `seeds`. With bounds or constraints the same check covers the
directions they leave free, and the solver first tries to walk off a saddle.
Above 2048 unknowns a saddle is only searched for: a way down, if found, is
proof, and finding none is not, so the witness says so and is not `certified`.
Multi-start runs of an argmin also compare the *points*
the starts reached, not just their objectives: "10 starts: objectives agree,
but 4 distinct solutions (not unique)". A converged objective containing an
integral is re-evaluated once at double quadrature; if the two disagree, the
run is NOT converged and the note says the integral is under-resolved (a
solution can game a fixed Gauss rule). The same check runs on a compiled
deterministic solve. Notes also flag non-smooth objectives,
unresolved Chebyshev series on function unknowns,
optima on the edge of a grid, constraint violation, constraints that appear
infeasible (the violation stays put while the penalty grows), and objectives
that appear unbounded (the iterates ran away).

Scripts need not parse the note. `w.reason` says why the solver stopped —
`"gradient"` (the first-order test passed), `"stalled"` (the objective
stopped decreasing first), `"iteration limit"`, `"constraints"` (they appear
infeasible), `"budget"` (a stochastic run's fixed step count) — and
`w.curvature` carries the second-order verdict — `"strict"`, `"flat"`,
`"saddle"`, `"inconclusive"` (`None` when it was not tested). The two fields are
independent: a saddle passes the first-order test, so it reports
`reason == "gradient"` with `converged` False — `w.curvature` is what names
it. So "stalled with the constraints met" is distinguishable from a real
failure: `w.reason == "stalled" and w.violation < 1e-6`.

### Sweeps, refinement ladders, edits

Three Python-side tools run a program many times and keep the bookkeeping:

```python
s = p.sweep("fit", lr=[0.02, 0.05, 0.1], seed=range(8))
s.objective            # labelled array, shape (3, 8)
s["w"]                 # solutions, stacked on the sweep axes
s.witnesses[1, 3]      # the full witness of lr=0.05, seed=3
```

`sweep` solves once per combination of the named data symbols (`seed` sweeps
the program seed); each entry equals a separate `Program(..., data, seed)`
run with those values.

```python
r = p.refine("area", v=[(8, 8), (14, 12), (20, 18)])
print(r)               # a per-level table of objective and solution movement
r.resolved             # the last refinement left the objective in place
```

`refine` re-solves at rising resolution — the `disc` sizes of a function
unknown (each solve warm-starts from the previous level's Chebyshev
coefficients, zero-padded), `quad`, or a data symbol such as a mode count —
and reports how far the objective and solution still move. The witness
certifies only the discretised problem it was handed; the ladder is the
check *across* discretisations, and an under-resolved program is flagged
because its last step still moves the answer.

```python
p2 = p.edit(A="A[g] = R[g] - mean(R)")       # a program variant, no string surgery
```

`edit` replaces one definition by name, `where` blocks included; for a
recurrence family the replacement's index picks the equation (`th="th[k] =
..."` leaves `th[0]` alone), and missing or ambiguous names raise.
`examples/files/grpo/variants.py` builds all ten GRPO variants this way.

---

## 10. Compiling to JAX

```
sel compile model.sel -o model.py                  # data shapes from the file's own loaders
sel compile model.sel -o model.py --data data.npz  # or from example data
```

The output is one readable Python file needing only `jax`, `numpy` (and
`scipy`, `PIL` where used). `program(**data)` returns a namespace; a selection
`fit` becomes `fit_objective(params)`, `fit_init()`, `fit_solve()` and a cached
`fit()`. Tensor values that read trained parameters are functions
(`ns.loss()`). The output reproduces the interpreter, including random
initialisation, and exports through `jax.export` to StableHLO.

Smooth nested selections compile: an inner `@[z: [n]] ...` becomes a Newton
solve that is differentiable by the implicit function theorem
(`solve_implicit` / `solve_kkt` in the generated prelude), so bilevel
programs run as standalone JAX (see `examples/files/bilevel/`). Equality
constraints compile through the KKT system; simple bounds (`x >= 0`) go to
L-BFGS-B; general inequality constraints run the same augmented Lagrangian
as the interpreter (`solve_al`). Function unknowns of any arity compile as a
coefficient tensor plus Clenshaw evaluation (`cheb_fn`); min-max games
compile to gradient descent-ascent as one `lax.scan` (`gda_scan`); coupled
recurrences in `where` blocks compile to one `lax.scan`.

`fit_solve()` returns `(params, info)`. `info["converged"]` is False at a
saddle, judged on the directions the bounds and constraints leave free, and
`info["note"]` says what the check found or that it did not run. Like the
interpreter, a compiled constrained solve first tries to walk off a saddle.
`True` means a saddle was ruled out; where it could not be (a non-smooth
objective, float32, more than 2048 unknowns) `info["converged"]` is `None`,
as it is after a stochastic run's fixed step count. `info["caveats"]` lists
the reasons found to doubt the answer.

A game is judged the same way, in `sel` and compiled: with the other player's
choice held, the first player must be at a minimum and the second at a
maximum. Where one has a better move `converged` is `False`, and the note says
which.

Not compiled yet (they become stubs raising `NotImplementedError` with the
reason, or an error with `--strict`): bare `@ ... ?w` *inside an expression*
(name the variable and its shape), constrained or module-valued min-max
games, nested selections over several variables or function unknowns,
continuum-collocated constraints (`st div(u)(x, y) = 0`), `via eigen`
(a generalized eigensolve; run it with sel), and coupled
recurrences at the top level (put them in a `where` block).

---

## 11. Typing it

Everything has an ASCII spelling. Unicode input is accepted and normalised;
`python -m sel FILE --unicode` prints the pretty form.

| Type | Means | Unicode |
| --- | --- | --- |
| `@` / `argmin` | argmin | |
| `@+` / `argmax` | argmax | |
| `\|\|x\|\|` | norm | `‖x‖` |
| `\` | lambda | `λ` |
| `<=` `>=` `!=` | comparisons | `≤` `≥` `≠` |
| `~` | "drawn from" | `∼` |
| `->` | function type | `→` |
| `.` | contraction | `·` |
| `*` | times | `×` |
| `'` | derivative / gradient | `∇` |
| `+[` / `sum[` | sum binder | `Σ` `∑` |
| `*[` / `prod[` | product binder | `∏` |
| `$a` / `all` | for all | `∀` |
| `$e` / `any` | exists | `∃` |
| `int` / `$int` | integral | `∫` |
| `E` | expectation | `𝔼` |
| `inf` / `$inf` | infinity | `∞` |
| `R` `Z` `B` (after `:`) | reals, integers, booleans | `ℝ` `ℤ` `𝔹` |
| `alpha`, `theta`, ... | Greek names | `α`, `θ`, ... |

### Types (optional)

```math
x\in\mathbb R^n,\qquad W\in\mathbb R^{m\times n},\qquad u:\mathbb R\to\mathbb R,\qquad v:[0,1]\to\mathbb R,\qquad D\ \text{a set of pairs in}\ \mathbb R^n\times\mathbb R
```

```sel
x : R[n]
W : R[m, n]
u : R -> R
v : 0..1 -> R
D : Data[(R[n], R)]
```

---

## 12. Built-in functions

| Group | Names |
| --- | --- |
| Elementwise | `exp log sqrt abs sign sin cos tanh sigmoid relu softplus clip atan2 erf log1p expm1`, `mod(a, n)` (floored, so `mod(-1, 5)` is 4 and periodic grids wrap; integers stay integers, so the result can index -- `v[mod(i + 1, n)]`), `floor(x)` (piecewise constant: the witness warns that a zero gradient means nothing and points at `via nelder` / `via grid`), `select(c, a, b)` (elementwise conditional; unlike mask arithmetic `c*a + (1-c)*b`, a NaN or infinity in the unchosen branch never reaches the value — write Huber as `select(r <= d, r^2/(2 d), r - d/2)`) |
| Reductions | `sum prod mean min max std var logsumexp top` (`top`: index of the largest; one-argument `min(v)` / `max(v)` reduce, `min(a, b)` / `max(a, b)` stay elementwise) |
| Learning | `softmax xent` (cross-entropy from logits and a label), `norm` (layer norm), `onehot(i, k)`, `flat`, `standard(X)`, `H` (entropy), `sg(x)` (stop-gradient: evaluates to x, contributes no gradient -- MeanFlow / consistency / EMA targets, detach between supervision cycles) |
| Tensors | `topk(v, k)` (0/1 mask over the last axis marking the k largest; block-sparse attention is `softmax(s + log(topk(s, k)))`), `sort(v)` (last axis), `concat(a, b, ...)` (last axis, scalars allowed), `reshape(x, n1, n2, ...)` (row-major, one size may be -1, a size mismatch raises), `len(v)` (static size of the leading axis, usable in ranges and shapes), `logdet(S)` (log det via slogdet; NaN when the determinant is not positive); `transpose(X)` is a prelude definition (`transpose(X)[i, j] = X[j, i]`) |
| Distributions | `N U draw KL` |
| Random streams | `rng(seed, n)` (n starting states), `rngstep(x)` (the next state, elementwise), `rngunit(x)` (reads a number in [0, 1) from a state; a prelude definition): a stream the program carries itself, below |
| Prelude | `eye(k) diag(a) trace(A) outer(p, q) cumsum(a) roll(a, k) tan sinh cosh acos asin` -- not builtins: one-line SEL definitions in `prelude.sel` (`roll(a, k)[i: 0..len(a)-1] = a[mod(i - k, len(a))]`), shadowed by a program's own names like everything else there |
| Calculus | `dx dy lap lap3 div div3 curl` -- not builtins: SEL definitions in `prelude.sel`, written with the gradient binder (`dx(f) = \\x y. '[x] f(x, y)`); the canonical partial derivative of any arity is `'[x] u(x, y, z)` |
| Combinators | `map(f)` (apply f to every row), `par(n, f)` (n fresh copies, outputs concatenated) |
| Arrays | `zeros ones linspace logspace` |
| Data | `corpus text csv npz images data windows vocab train test inputs targets rows classes column` |
| Constants | `inf pi` (a program definition of `pi` shadows the constant) |


### A random stream the program carries

`E[x ~ D]` and `draw` sample inside a solve, and their numbers belong to the
implementation. A simulation wants a stream it can carry through its own
recurrence, the same on every machine:

```math
\begin{aligned}
\mathrm{coin}(p)&=(s_0,\dots,s_T),\qquad T=1000 \\
x_t&=\mathrm{rngstep}(x_{t-1}),\qquad x_0=\mathrm{rng}(7,1) \\
s_t&=s_{t-1}+\big[\,\mathrm{rngunit}(x_{t-1})_0\lt p\,\big],\qquad s_0=0
\end{aligned}
```

```sel
T = 1000
coin(p) = s
  where x[t: 0..T] = rngstep(x[t-1])
        x[0] = rng(7, 1)
        s[t: 0..T] = s[t-1] + (rngunit(x[t-1])[0] < p)
        s[0] = 0
```

The bits are part of the language, so every implementation must give these:

- **State**: a whole number from 1 to 2^32 - 1, kept whole in f32 programs too.
- **`rngstep(x)`** is xorshift32: `x ^= x << 13`, `x ^= x >> 17`, `x ^= x << 5`,
  on 32 bits. It visits every state once in 2^32 - 1 steps.
- **`rngunit(x)`** is `floor(x / 2^16) / 2^16`: a multiple of 1/65536, exact in f32.
- **`rng(seed, n)`**: state k (from 0) is the seed after (k + 1) J steps, where J
  is the largest number up to (2^32 - 1) / (n + 1) with no factor in common with
  2^32 - 1. The n streams do not meet for J steps: 33 million for n = 128. Streams
  from two different seeds carry no such promise.

A recurrence that starts from `rng` must stay a state; `rngstep` refuses a
real number. The generator is small enough for hardware
and good enough for simulation; its bits are linear, so it is not for
cryptography or for tests of randomness.

---

## 13. Rules that catch people

* **Binder bodies stop before comparisons** (so `st +[i] q[i] = 1` works bare) —
  except `all` and `any`, which take the comparison in: `all[i] y[i] > 0` means
  `all[i] (y[i] > 0)`.
* **`.` binds looser than juxtaposition**: `f x . f y` is `(f x) . (f y)`.
* **A tensor times a function scales it**: `p log p` is `p * log p`, because
  the juxtaposition `p log` is the scaled function `\x. p * log x`.
* **Infix `-` follows its spacing**: `a - b` and `a-b` (so `s[t-1]`) subtract;
  `f -x` -- spaced then glued -- applies `f` to `(-x)`. Don't write subtraction
  with asymmetric spaces.
* **`--` always starts a comment**, so `a--b` is `a` then a comment.
* **Slices are inclusive**: `T[0..9]` has 10 rows.
* **`=` inside an expression is equality**: `acc = E[(x, y) ~ Dte] (top(clf x) = y)`.
* **`E` is reserved.** `R`, `Z`, `B` are type names only after `:`, so `R(l)` is an ordinary function.
* **Constrained selections inside calls need parentheses**: `f((@ x st a), b)`.
* **Top-level recurrence base cases go on their own line** (`s[0] = 0`); inside `where`, commas are fine.
* **`batch` only affects stochastic solvers** (`adam`, `sgd`, `gda`); `lbfgs` and `newton` always use all the data.

---

## 14. Cookbook

**Hello world: next character in Shakespeare**

```math
\mathrm{fit}=\arg\min_{W}\ \mathbb E_{(x,y)\sim D_{tr}}\ \mathrm{xent}\big(W_x,\ y\big),\qquad \mathrm{loss}=\mathbb E_{(x,y)\sim D_{te}}\ \mathrm{xent}\big(W_x,\ y\big),\qquad W\in\mathbb R^{V\times V}
```

```sel
C     = corpus("tinyshakespeare")
V     = vocab(C)
D     = windows(C, 1)
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

bigram(v) ? Wt[v, v] = \c. Wt[c]
model = bigram(V)

fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024

loss  = E[(x, y) ~ Dte] xent(model x, y)
```

**Step up: 8 characters of context**

```math
\begin{aligned}
\mathrm{net}(x)&=W_2\tanh\big(W_1\,\mathrm{flat}(E_x)+b_1\big)+b_2,\qquad E\in\mathbb R^{V\times16},\ W_1\in\mathbb R^{256\times128},\ W_2\in\mathbb R^{V\times256} \\
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{tr}}\ \mathrm{xent}\big(\mathrm{net}(x),\ y_7\big),\qquad \mathrm{loss}=\mathbb E_{(x,y)\sim D_{te}}\ \mathrm{xent}\big(\mathrm{net}(x),\ y_7\big)
\end{aligned}
```

```sel
C     = corpus("tinyshakespeare")
V     = vocab(C)
D     = windows(C, 8)
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

embed(v, d) ? Em[v, d] = \x. Em[x]
lin(n, m) ? W[m, n], b[m] = \x. W x + b
net   = embed(V, 16) >> flat >> lin(128, 256) >> tanh >> lin(256, V)

fit   = @ E[(x, y) ~ Dtr] xent(net x, y[7])
fit   via adam(0.003, 4000) batch 256

loss  = E[(x, y) ~ Dte] xent(net x, y[7])
```

**Image classifier from a folder**

```math
\begin{aligned}
\mathrm{clf}(x)&=W\,\mathrm{flat}(x)+b,\qquad W\in\mathbb R^{2\times64} \\
\mathrm{fit}&=\arg\min_{W,b}\ \mathbb E_{(x,y)\sim D_{tr}}\ \mathrm{xent}\big(\mathrm{clf}(x),y\big),\qquad \mathrm{acc}=\mathbb E_{(x,y)\sim D_{te}}\big[\mathrm{top}(\mathrm{clf}(x))=y\big]
\end{aligned}
```

```sel
lin(n, m) ? W[m, n], b[m] = \x. W x + b
I   = images("imgs", 8)
Dtr = train(I, 0.75)
Dte = test(I, 0.75)
clf = flat >> lin(64, 2)
fit = @ E[(x, y) ~ Dtr] xent(clf x, y)
fit via adam(0.05, 300) batch 16
acc = E[(x, y) ~ Dte] (top(clf x) = y)
```

**k-means with restarts**

```math
\mathrm{km}=\arg\min_{\mu\in\mathbb R^{k\times2}}\ \sum_i\ \min_c\ \|\mathit{xk}_i-\mu_c\|^2
```

```sel
km = @[mu: [k, 2]] +[i] _[c] ||xk[i] - mu[c]||^2
km via lbfgs seeds 0..9
```

**A differential equation, solved for a function**

```math
\mathrm{osc}=\arg\min_{u}\ \int_0^{10}\big(u''(t)+c\,u'(t)+\mathit{kk}\,u(t)\big)^2\,dt\quad\text{s.t.}\quad u(0)=1,\ u'(0)=0
```

```sel
osc = @[u: R -> R] int[t: 0..10] (u''(t) + c u'(t) + kk u(t))^2
        st  u(0) = 1, u'(0) = 0
osc via lsq disc u: cheb(32)
```

**A PDE: Poisson on the unit square** (`dx`/`dy` are partial derivatives;
the bubble factor makes the zero boundary exact, no constraints needed)

```math
\begin{aligned}
f(x,y)&=2\pi^2\sin(\pi x)\sin(\pi y),\qquad u(x,y)=x(1-x)\,y(1-y)\,v(x,y) \\
\mathrm{pois}&=\arg\min_{v}\ \int_0^1\!\!\int_0^1\big(u_{xx}+u_{yy}+f\big)^2\,dx\,dy
\end{aligned}
```

```sel
ff(x, y) = 2 pi^2 sin(pi x) sin(pi y)
pois = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (dx(dx(u))(x, y) + dy(dy(u))(x, y) + ff(x, y))^2
  where u(x, y) = x (1 - x) y (1 - y) v(x, y)
pois via lsq disc v: cheb(8, 8)
```

**Model predictive control**

```math
\mathrm{mpc}=\arg\min_{u\in\mathbb R^{H\times1}}\ \sum_t\big(\|x_{t+1}\|^2+0.1\,\|u_t\|^2\big),\qquad x_t=A_m x_{t-1}+B_m u_{t-1},\quad x_0=x^0
```

```sel
mpc = @[u: [H, 1]] +[t] (||x[t+1]||^2 + 0.1 ||u[t]||^2)
  where x[t] = Am x[t-1] + Bm u[t-1], x[0] = x0
```

**GRPO** (the whole algorithm; `examples/files/grpo/grpo.sel`)

```math
\begin{aligned}
\pi(W,c)_a&=\frac{e^{W_{ca}}}{\sum_{a'}e^{W_{ca'}}},\qquad \log p(W,c,a)=\log\pi(W,c)_a \\
\mathrm{surrogate}(W,W_o,c)&=\sum_g\frac{\min\big(\rho_gA_g,\ \mathrm{clip}(\rho_g,1-e,1+e)\,A_g\big)}{G},\qquad s\sim\pi(W_o,c)^G \\
R_g&=r_{c,s_g},\qquad A_g=\frac{R_g-\mathrm{mean}(R)}{\mathrm{std}(R)+10^{-6}},\qquad \rho_g=\exp\big(\log p(W,c,s_g)-\log p(W_o,c,s_g)\big) \\
\mathrm{kl}(W,c)&=\mathbb E_{a\sim\pi(W,c)}\big[\log p(W,c,a)-\log p(W_0,c,a)\big] \\
\theta_k&=\arg\max_{W\in\mathbb R^{C\times K}}\ \mathbb E_{c}\Big[\mathrm{surrogate}(W,\theta_{k-1},c)-b\,\mathrm{kl}(W,c)\Big],\qquad \theta_0=W_0 \\
\mathrm{score}(W)&=\mathbb E_{c}\ \mathbb E_{a\sim\pi(W,c)}\ r_{c,a},\qquad \mathrm{curve}_k=\mathrm{score}(\theta_k)
\end{aligned}
```

```sel
pi(W, c)      = %[a] -W[c, a]
logp(W, c, a) = log pi(W, c) a

surrogate(W, Wo, c) = +[g] min(rho[g] A[g], clip(rho[g], 1 - e, 1 + e) A[g]) / G
  where s      = draw(pi(Wo, c), G)
        R[g]   = r[c, s[g]]
        A[g]   = (R[g] - mean(R)) / (std(R) + 1e-6)
        rho[g] = exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))

kl(W, c)  = E[a ~ pi(W, c)] (logp(W, c, a) - logp(W0, c, a))

prompts   = data(cs)
th[k]     = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0]     = W0
th via adam(0.05, 4) iterations 40

score(W)  = E[c ~ prompts] E[a ~ pi(W, c)] r[c, a]
curve[k]  = score(th[k])
```

Variants are one-line edits, e.g. Dr. GRPO: `A[g] = R[g] - mean(R)`;
clip-higher: `clip(rho[g], 1 - e, 1 + 0.28)`.

---

## 15. Not supported yet

Constraints in min-max games; differentiating through inner selections with
inequality constraints, or over network parameters; neural
discretisation of function unknowns (`disc u: mlp(...)`); the
`inner R: closed` strategy option. Both options parse, and are refused when
the selection runs or compiles.
