# Language Tour & Hello World

In Selection Calculus (`sel`), a program states **what** is chosen, an optional `via` line states **how** it is solved, and every solve returns a **witness** reporting how the answer was found and how far to trust it.

---

## Selections and Witnesses

Least squares chooses `w` to minimise the squared residual:

```math
\hat w \;=\; \arg\min_{w}\ \lVert y - Xw\rVert^2
```

```
fit = @ ||y - X ?w||^2            -- least squares: choose w to minimise the residual
fit via lbfgs                     -- optional: how to solve it
```

The answer is not a bare number — it is evidence. On a non-smooth objective such as `k`-means across multiple random starts, the witness flags both start disagreement and non-smoothness directly:

```math
\hat\mu \;=\; \arg\min_{\mu}\ \sum_i \min_c\ \lVert x_i - \mu_c\rVert^2
```

```
km = @[mu: [k, 2]] +[i] _[c] ||x[i] - mu[c]||^2       -- k-means
km via lbfgs seeds 0..9
```

```
argmin km: objective 12.5351 via lbfgs
  converged in 9 iterations, gradient norm 1.46e-08
  10 starts: objectives 12.5351 .. 487.563 (DISAGREE)
  mu = [[-0.0534811, 3.99551], [3.84876, -0.0678297], [-0.00732273, -0.0487387]]
  note: local search; the objective is not smooth (min[...]), so the gradient
        test of convergence is unreliable -- check the solution directly
```

---

## One Line Each

Every snippet below runs in [`examples/`](../examples/README.md) and is checked against an independent numerical reference (`numpy.linalg.lstsq`, closed forms, SciPy, RK45, or finite differences).

### Bilevel Hyperparameter Tuning (Differentiating Through a Solver)

```math
\min_{\lambda \ge 0}\ \lVert y_v - X_v\,\hat w(\lambda)\rVert^2
\qquad\text{where}\qquad
\hat w(\lambda) = \arg\min_w\ \lVert y - Xw\rVert^2 + \lambda\lVert w\rVert^2
```

```
tune = @[l >= 0] ||yv - Xv R(l)||^2                          -- a hyperparameter, tuned by
                                                             -- differentiating THROUGH the
                                                             -- inner ridge solve R(l)
```

### Softmax Attention (Soft Selection `%`)

```math
\mathrm{attn}(Q, K, V)_i \;=\; \sum_j \frac{e^{Q_i \cdot K_j/\sqrt d}}{\sum_{j'} e^{Q_i \cdot K_{j'}/\sqrt d}}\, V_j
```

```
attn(Q, K, V)[i] = E[j ~ %[j; sqrt(d)] -Q[i] . K[j]] V[j]    -- softmax attention, exactly
```

### Direct Preference Optimisation (DPO)

```math
\max_{W}\ \mathbb{E}_{(c,\,w,\,l) \sim P}\ \log\sigma\!\Big(\beta\,\big(\Delta_W(c, w) - \Delta_W(c, l)\big)\Big),
\qquad \Delta_W(c, y) = \log\tfrac{\pi_W(y\mid c)}{\pi_{\mathrm{ref}}(y\mid c)}
```

```
dpo = @+[W: [C, K]] E[(c, w, l) ~ P]                         -- DPO; IPO, SimPO and ORPO are
        lsig(b (dlp(W, c, w) - dlp(W, c, l)))                -- one-line edits of this line
```

### Variational PDEs (Minimal Surface / Soap Film)

```math
\begin{aligned}
\min_{v}\ &\int_0^1\!\!\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy \\
&u(x,y)=g(x,y)+x(1-x)\,y(1-y)\,v(x,y),\qquad g(x,y)=a\sin(2\pi x)\,(1-y),\quad a=0.4
\end{aligned}
```

```
a = 0.4
g(x, y) = a sin(2 pi x) (1 - y)                              -- the height of the wire frame

area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1]               -- a soap film: the minimal-
         sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)             -- surface PDE as an argmin
  where u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)
```

---

## Hello World: Complete Training Program in 10 Lines

[`examples/files/hello/shakespeare.sel`](../examples/files/hello/README.md) expresses data loading, train/test splitting, model parameters, training objective, optimizer schedule, and held-out evaluation in one file:

```math
\hat W = \arg\min_{W}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{bigram}_W(x),\, y\big),
\qquad \mathrm{loss} = \mathbb{E}_{(x,\,y) \sim D_{\mathrm{te}}}\ \mathrm{xent}\big(\mathrm{bigram}_{\hat W}(x),\, y\big)
```

```
C     = corpus("tinyshakespeare")         -- 1.1M characters, 65 distinct
V     = vocab(C)
D     = windows(C, 1)                      -- (x, y): each character and the one after it
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

bigram(v) ? Wt[v, v] = \c. Wt[c]          -- logits for the next character, given this one
model = bigram(V)

fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024

loss  = E[(x, y) ~ Dte] xent(model x, y)  -- held-out cross-entropy, nats per character
```

Run it from a checkout:

```sh
python examples/files/hello/run.py
```

The bigram reaches `2.464` nats/char in ~6 seconds (a count-based bigram on the same split scores `2.455`); passing `--mlp` trains an 8-character MLP that reaches `1.797` nats/char.

---

## Using `sel` from Python

```python
from sel import Program

p = Program("fit = @ ||y - X ?w||^2", data={"X": X, "y": y})
w = p.run("fit")          # returns a Witness: values, objective, method, convergence evidence
w["w"]                    # solved parameter array
p.eval("X w")             # solved names remain readable in the program's scope
```

```math
\mathrm{fit}=\arg\min_{w}\ \|y-Xw\|^2
```

For every language construct, module combinator (`>>`, `**`, `&`), binder, and `via` solver option, see [`GUIDE.md`](../GUIDE.md) and [`CHEATSHEET.md`](../CHEATSHEET.md).
