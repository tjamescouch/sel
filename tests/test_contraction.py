"""The `.` inner product must compile to a contraction (dot_general), never
a broadcast elementwise product: attention's speed and memory live on it.

The guard compiles a small attention block and checks the optimized HLO for
rank-5 tensors of real extent -- the signature of `q[h, i] . k[h, j]`
broadcasting to (batch, i, heads, j, dk) under the nested index vmaps
(652 -> 96 ms/step and 14 -> 3.3 GB at stories scale, when fixed)."""
import glob
import os
import re
import subprocess
import sys

import pytest

pytest.importorskip("jax")

SRC = '''
V = 20
pos[i: 0..15] = i
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
embed(v, dm) ? Em[v, dm] = \\x. Em[x]
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))
attn() ? Wq[2, 8, 12], Wk[2, 8, 12], Wv[2, 8, 12], Wo2[2, 12, 8] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..1] Wo2[h] E[j ~ %[j; 2] M[i, j] - q[h, i] . k[h, j]] v[h, j]
net = embed(V, 12) >> attn() >> out(12, V)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / 16
fit via adam(0.01, 2) batch 8
'''

RUN = '''
import os, sys
import numpy as np, sel
from sel.data import WindowSet
rng = np.random.default_rng(0)
tok = rng.integers(0, 20, size=4000).astype(np.int32)
p = sel.Program(sys.argv[1], data=dict(Dtr=WindowSet(tok, 16)))
p.run("fit")
'''


def test_attention_compiles_to_contractions(tmp_path):
    d = tmp_path / "hlo"
    env = dict(os.environ,
               XLA_FLAGS=f"--xla_dump_hlo_as_text --xla_dump_to={d}")
    subprocess.run([sys.executable, "-c", RUN, SRC], env=env, check=True,
                   cwd=tmp_path, capture_output=True)
    steps = glob.glob(f"{d}/*jit_step*after_optimizations.txt")
    assert steps, "no optimized training-step module was dumped"
    bad = set()
    for path in steps:
        for shape in re.findall(r"f(?:32|64)\[(\d+(?:,\d+){4,})\]", open(path).read()):
            dims = [int(x) for x in shape.split(",")]
            if sum(x > 1 for x in dims) >= 5:       # rank-5 of real extent
                bad.add(shape)
    assert not bad, (f"attention materialized rank-5 tensors {sorted(bad)}: "
                     "the `.` contraction is broadcasting under vmap again")
