"""Data for the bilevel suite: a simulated oscillator trajectory, a ridge
train/validation split, and a set of quadratic meta-learning tasks."""
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).parent
r = np.random.default_rng(0)

# oscillator: damp = 0.4, stiff = 2.5, x0 = 1, v0 = 0.3, forced by a known input
DT, T = 0.05, 40
DAMP, STIFF, X0, V0 = 0.4, 2.5, 1.0, 0.3
u = np.sin(np.linspace(0.0, 4.0, T))
x, v = np.empty(T + 1), np.empty(T + 1)
x[0], v[0] = X0, V0
for t in range(1, T + 1):
    x[t] = x[t - 1] + DT * v[t - 1]
    v[t] = v[t - 1] + DT * (u[t - 1] - STIFF * x[t - 1] - DAMP * v[t - 1])

# ridge: a train/validation split with noise, so the tuned penalty is interior
d, ntr, nva = 5, 24, 60
wt = r.normal(size=d)
Xtr, Xva = r.normal(size=(ntr, d)), r.normal(size=(nva, d))
ytr = Xtr @ wt + 1.5 * r.normal(size=ntr)
yva = Xva @ wt + 1.5 * r.normal(size=nva)

# implicit MAML: task training optima and validation targets
ntasks, d2 = 8, 3
THtr = r.normal(size=(ntasks, d2))
THva = THtr + 0.3 * r.normal(size=(ntasks, d2))

np.savez(HERE / "data.npz", xobs=x, u=u, x0=X0,
         Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, d=d,
         THtr=THtr, THva=THva, d2=d2)
print("wrote", HERE / "data.npz")
