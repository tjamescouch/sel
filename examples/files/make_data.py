"""Write examples/files/data.npz for examples/files/programs.sel.

The meta-learning example also needs two helper functions (fst, snd) that
pick a task's inputs and targets; run_examples.py passes them in.
"""
from pathlib import Path

import numpy as np

r = np.random.default_rng(0)
d = 8
X, Xv = r.normal(size=(40, d)), r.normal(size=(30, d))
wt = r.normal(size=d)
centres = np.array([[0, 0], [4, 0], [0, 4.0]])
a = r.uniform(0, np.pi, 100)
Xm = np.vstack([np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(a), 0.5 - np.sin(a)]])
np.savez(
    Path(__file__).with_name("data.npz"),
    X=X, y=X @ wt + 0.5 * r.normal(size=40), Xv=Xv, yv=Xv @ wt + 0.5 * r.normal(size=30),
    xs=np.vstack([r.normal(size=(30, 2)) + 2.5, r.normal(size=(30, 2)) - 2.5]),
    ys=np.r_[np.ones(30), -np.ones(30)], C=1.0,
    xk=np.vstack([c + 0.3 * r.normal(size=(30, 2)) for c in centres]), k=3,
    c=0.3, kk=4.0,
    Xm=Xm + 0.08 * r.normal(size=Xm.shape), Ym=np.r_[np.zeros(100, int), np.ones(100, int)],
    Qa=r.normal(size=(5, 4)), Ka=r.normal(size=(7, 4)), Va=r.normal(size=(7, 3)),
    # v0.2
    Am=np.array([[1.0, 0.1], [0.0, 1.0]]), Bm=np.array([[0.0], [0.1]]), x0=np.array([1.0, 0.0]), H=20,
    Xg=r.normal(size=(500, 2)) * [0.5, 2.0] + [1.0, -3.0],
    TX=r.normal(size=(12, 6, 3)), TY=r.normal(size=(12, 6)),
    Bg=r.normal(size=(3, 2)), cg=r.normal(size=3), dg=r.normal(size=2),
    Xr=3.0 + 0.5 * r.normal(size=(256, 1)),
)

# a text file: 20,000 characters from a Markov chain over "abcd "
here = Path(__file__).parent
P = r.dirichlet(np.ones(5) * 0.5, size=5)
s = [0]
for _ in range(20000):
    s.append(r.choice(5, p=P[s[-1]]))
(here / "corpus.txt").write_text("".join("abcd "[i] for i in s))

# an image folder: two classes of 12x12 grayscale images
from PIL import Image  # noqa: E402

for cls, centre in (("dark", 0.1), ("light", 0.9)):
    d = here / "imgs" / cls
    d.mkdir(parents=True, exist_ok=True)
    for k in range(40):
        a = np.clip(0.5 + 0.25 * r.normal(size=(12, 12)), 0, 1)
        a[3:9, 3:9] = centre + 0.05 * r.normal(size=(6, 6))
        Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8), mode="L").save(d / f"{k}.png")

print("wrote", here / "data.npz", here / "corpus.txt", here / "imgs")
