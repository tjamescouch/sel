"""The dual-lag corpus: next = (x[t-2] + x[t-10]) mod 4 with
probability 0.9, else uniform, over "abcd". Mod-4 addition makes
either lag alone worthless. Deterministic; duallag.txt is committed so
the program is paste-safe, and this regenerates it byte for byte."""
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent


def gen(n=20010, seed=0, p=0.9, lags=(2, 10)):
    rng = np.random.default_rng(seed)
    x = list(rng.integers(0, 4, size=max(lags)))
    while len(x) < n:
        if rng.random() < p:
            x.append(sum(x[-l] for l in lags) % 4)
        else:
            x.append(int(rng.integers(0, 4)))
    return "".join("abcd"[v] for v in x)


if __name__ == "__main__":
    (HERE / "duallag.txt").write_text(gen())
    print("wrote duallag.txt")
