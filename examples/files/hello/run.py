"""Hello world: train shakespeare.sel, report held-out loss, sample some text,
and (bigram mode, if matplotlib is installed) draw the learned transition matrix.

    python examples/files/hello/run.py            # bigram (about 10 s); writes hello.png
    python examples/files/hello/run.py --mlp      # 8-character context MLP (about 25 s)
"""
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

import sel

here = pathlib.Path(__file__).parent
mlp = "--mlp" in sys.argv
p = sel.load(here / ("shakespeare_mlp.sel" if mlp else "shakespeare.sel"))
C = p["C"]
print(C)

w = p.run("fit")
print(w)
L = float(p.eval("loss"))
print(f"held-out loss {L:.4f} nats/char = {L / np.log(2):.3f} bits/char "
      f"(uniform over the vocabulary would be {np.log(len(C.vocab)):.3f} nats)")

# sampling is plain Python on the trained model: SEL defines and fits, you drive it
net = p.fn("net" if mlp else "model")
ctx = 8 if mlp else 1
ids = list(C.encode("ROMEO:\nO, she"))      # at least as long as the context
key = jax.random.PRNGKey(0)
for _ in range(300):
    x = jnp.array(ids[-ctx:]) if mlp else ids[-1]
    logits = jnp.asarray(net(x))
    key, sub = jax.random.split(key)
    ids.append(int(jax.random.categorical(sub, logits)))
print("-" * 40)
print(C.decode(ids))

if mlp:
    raise SystemExit(0)                     # the picture belongs to the bigram
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

plt.style.use("dark_background")
# the trained bigram IS a picture: P(next char | this char), one row per character
Wt = np.asarray(w["bigram0.Wt"])
P = np.exp(Wt - Wt.max(axis=1, keepdims=True))
P /= P.sum(axis=1, keepdims=True)
labels = ["\\n" if c == "\n" else "·" if c == " " else c for c in C.vocab]

fig, ax = plt.subplots(figsize=(9.6, 9.0), dpi=160)
im = ax.imshow(P, cmap="magma", norm=LogNorm(vmin=1e-4, vmax=1.0))
ax.set_xticks(range(len(labels)), labels, fontsize=6.5, family="monospace")
ax.set_yticks(range(len(labels)), labels, fontsize=6.5, family="monospace")
ax.tick_params(length=0)
ax.set_xlabel("next character")
ax.set_ylabel("this character")
ax.set_title("What the bigram learned: P(next | this) over Shakespeare\n"
             "fit = @ E[(x, y) ~ Dtr] xent(model x, y)       (· is space)")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="probability (log scale)")
fig.tight_layout()
fig.savefig(here / "hello.png")
print(f"wrote {here / 'hello.png'}")
