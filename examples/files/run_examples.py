"""Solve every selection in the example programs and print the witnesses.

    python examples/files/run_examples.py                      # programs.sel and learning.sel
    python examples/files/run_examples.py learning.sel         # one file
    python examples/files/run_examples.py programs.sel meta    # one selection
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from sel import load  # noqa: E402

here = Path(__file__).parent
with np.load(here / "data.npz") as z:
    data = {k: z[k] for k in z.files}
data.update(fst=lambda T: T[0], snd=lambda T: T[1])
args = sys.argv[1:]
files = [a for a in args if a.endswith(".sel")] or ["programs.sel", "learning.sel"]
names = [a for a in args if not a.endswith(".sel")]
for f in files:
    prog = load(here / f, data, samples=32)
    print(f"== {f}\n")
    for name in names or prog.selections():
        t = time.time()
        print(prog.run(name))
        print(f"  ({time.time() - t:.1f} s)\n")
    if f == "learning.sel" and not names:
        print(f"test accuracy of the image classifier: {float(prog.eval('acc')):.3f}\n")
