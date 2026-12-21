"""The stories architecture hand-written in JAX, to time a training step against sel's.

    python examples/files/stories/hand_jax.py f64
    python examples/files/stories/hand_jax.py f32

Random weights and random tokens: only the step time is meaningful. The README's
"Against writing it by hand" section quotes these numbers.
"""
import os, sys, time
import jax, jax.numpy as jnp, numpy as np
f64 = sys.argv[1] == "f64"
jax.config.update("jax_enable_x64", f64)
dt = jnp.float64 if f64 else jnp.float32
V, D, DK, NH, DH, L, B, NB = 75, 192, 48, 4, 768, 128, 64, 3
rng = np.random.default_rng(0)
w = lambda *s: jnp.asarray(rng.standard_normal(s) / np.sqrt(s[-1]), dt)
P = {"Em": w(V, D), "P": w(L, D), "out": w(V, D)}
for b in range(NB):
    P.update({f"q{b}": w(NH, DK, D), f"k{b}": w(NH, DK, D), f"v{b}": w(NH, DK, D), f"o{b}": w(NH, D, DK),
              f"W1{b}": w(DH, D), f"b1{b}": jnp.zeros(DH, dt), f"W2{b}": w(D, DH), f"b2{b}": jnp.zeros(D, dt)})
def ln(x):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
future = jnp.triu(jnp.ones((L, L), bool), 1)
def loss(P, X, Y):                       # X, Y: (B, L)
    h = P["Em"][X] + P["P"]
    for b in range(NB):
        n = ln(h)
        q = jnp.einsum("hkd,bid->bhik", P[f"q{b}"], n)
        k = jnp.einsum("hkd,bjd->bhjk", P[f"k{b}"], n)
        v = jnp.einsum("hkd,bjd->bhjk", P[f"v{b}"], n)
        s = jnp.where(future, -jnp.inf, jnp.einsum("bhik,bhjk->bhij", q, k) / np.sqrt(DK))
        att = jnp.einsum("bhij,bhjk->bhik", jax.nn.softmax(s, -1), v)
        h = h + jnp.einsum("hdk,bhik->bid", P[f"o{b}"], att)
        h = h + jax.nn.relu(ln(h) @ P[f"W1{b}"].T + P[f"b1{b}"]) @ P[f"W2{b}"].T + P[f"b2{b}"]
    lp = jax.nn.log_softmax(ln(h) @ P["out"].T, -1)
    return -jnp.take_along_axis(lp, Y[..., None], -1).mean()
@jax.jit
def step(P, m, v, t, X, Y):
    g = jax.grad(loss)(P, X, Y)
    m = {k: 0.9 * m[k] + 0.1 * g[k] for k in P}
    v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in P}
    P = {k: P[k] - 0.001 * (m[k] / (1 - 0.9 ** t)) / (jnp.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8) for k in P}
    return P, m, v
m = {k: jnp.zeros_like(x) for k, x in P.items()}; v = dict(m)
data = [(jnp.asarray(rng.integers(0, V, (B, L))), jnp.asarray(rng.integers(0, V, (B, L)))) for _ in range(8)]
def run(n, P, m, v):
    t0 = time.perf_counter()
    for i in range(n):
        P, m, v = step(P, m, v, jnp.asarray(i + 1.0, dt), *data[i % 8])
    jax.block_until_ready(P["Em"]); return time.perf_counter() - t0, P, m, v
_, P, m, v = run(5, P, m, v)
for rep in range(2):
    t, P, m, v = run(100, P, m, v)
    print(sys.argv[1], f"{t / 100 * 1e3:.1f} ms/step")
