"""The ring's matrix written out entry by entry, and LAPACK's eigenvalues."""
import math

import numpy as np

N = 16


def matrix():
    K = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            K[i, j] = -0.15 * math.cos(0.7 * (i + j))
            if i == j:
                K[i, j] += 2 + 0.6 * math.cos(2 * math.pi * i / N)
            if abs(i - j) == 1:
                K[i, j] -= 1
            if abs(i - j) == N - 1:
                K[i, j] -= 0.5
    return K


def levels():
    return np.linalg.eigh(matrix())
