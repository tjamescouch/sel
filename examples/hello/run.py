"""Hello world: train shakespeare.sel, report held-out loss, sample some text.

    python examples/hello/run.py            # bigram (about 10 s)
    python examples/hello/run.py --mlp      # 8-character context MLP (about 25 s)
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

print(p.run("fit"))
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
