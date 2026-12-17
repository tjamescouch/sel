"""The `.` inner product must compile to a contraction (dot_general), never
a broadcast elementwise product: attention's speed and memory live on it.

The guard compiles a small attention block and checks the optimized HLO for
rank-5 tensors of real extent -- the signature of `q[h, i] . k[h, j]`
broadcasting to (batch, i, heads, j, dk) under the nested index vmaps
(652 -> 96 ms/step and 14 -> 3.3 GB at stories scale, when fixed). Both the
interpreter and the generated code are checked: they contract separately
(evaluator.contract and the prelude's contract -- SEL-10)."""
import glob
import os
import re
import subprocess
import sys

import pytest

pytest.importorskip("jax")

SRC = '''
V = 20
Dtr = windows(tok, 16)
pos[i: 0..15] = i
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
embed(v, dm) ? Em[v, dm] = \\x. Em[x]
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))
attn() ? Wq[2, 8, 12], Wk[2, 8, 12], Wv[2, 8, 12], Wo2[2, 12, 8] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..1] Wo2[h] E[j ~ %[j; 2] (M[i, j] - q[h, i] . k[h, j])] v[h, j]
net = embed(V, 12) >> attn() >> out(12, V)
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / 16
fit via adam(0.01, 2) batch 8
'''

RUN = '''
import sys
import numpy as np, sel
rng = np.random.default_rng(0)
tok = rng.integers(0, 20, size=4000).astype(np.int32)
p = sel.Program(sys.argv[1], data=dict(tok=tok))
p.run("fit")
'''

RUN_COMPILED = '''
import sys, types
import numpy as np
from sel.compiler import compile_source
rng = np.random.default_rng(0)
tok = rng.integers(0, 20, size=4000).astype(np.int32)
m = types.ModuleType("m")
exec(compile(compile_source(sys.argv[1], {"tok": tok}), "generated", "exec"), m.__dict__)
m.program(tok=tok).fit_solve()
'''


def broad_shapes(dump_dir, pattern):
    paths = glob.glob(f"{dump_dir}/{pattern}")
    assert paths, "no optimized HLO module was dumped"
    bad = set()
    for path in paths:
        for shape in re.findall(r"f(?:32|64)\[(\d+(?:,\d+){4,})\]", open(path).read()):
            dims = [int(x) for x in shape.split(",")]
            if sum(x > 1 for x in dims) >= 5:       # rank-5 of real extent
                bad.add(shape)
    return bad


def run_dumped(tmp_path, runner):
    d = tmp_path / "hlo"
    env = dict(os.environ,
               XLA_FLAGS=f"--xla_dump_hlo_as_text --xla_dump_to={d}")
    subprocess.run([sys.executable, "-c", runner, SRC], env=env, check=True,
                   cwd=tmp_path, capture_output=True)
    return d


def test_attention_compiles_to_contractions(tmp_path):
    bad = broad_shapes(run_dumped(tmp_path, RUN), "*jit_step*after_optimizations.txt")
    assert not bad, (f"attention materialized rank-5 tensors {sorted(bad)}: "
                     "the `.` contraction is broadcasting under vmap again")


def test_compiled_attention_contracts_too(tmp_path):
    bad = broad_shapes(run_dumped(tmp_path, RUN_COMPILED), "*after_optimizations.txt")
    assert not bad, (f"generated code materialized rank-5 tensors {sorted(bad)}: "
                     "the prelude's contract is broadcasting under vmap (SEL-10)")
