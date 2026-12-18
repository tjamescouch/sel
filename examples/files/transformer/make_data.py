"""Write markov2.txt: 20,000 characters of an order-2 Markov chain over
"abcd". The next character is (two-back + 1) mod 4 with probability 0.9 and
uniform otherwise -- so one character of context is worthless (the best any
bigram model can do is ln 4 = 1.386 nats) while two characters give about
0.36 nats. A causal transformer must attend two positions back to win.
"""
from pathlib import Path

import numpy as np

r = np.random.default_rng(1)
toks = [0, 1]
for _ in range(20000):
    toks.append(int((toks[-2] + 1) % 4 if r.uniform() < 0.9 else r.integers(0, 4)))
path = Path(__file__).with_name("markov2.txt")
path.write_text("".join("abcd"[t] for t in toks))
print(f"wrote {path} ({len(toks)} characters)")
