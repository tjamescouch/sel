"""The independent control: the same double well diagonalised in a
harmonic-oscillator basis at 40-digit precision with mpmath, split into
parity blocks (the even block's lowest level is E0, the odd block's is
E1). TABLE pins the output of levels() at N = 160 for the sweep the
example runs; levels() regenerates any row from scratch (about 30 s per
separation), and the generator is the only source of these digits.

The basis is converged: at a = 2.0 and a = 4.0 the levels move by less
than 6e-37 between N = 120 and N = 160 (measured when the table was
generated -- the shift is at the 40-digit arithmetic itself), far below
every bar the example sets.
"""

# a : (E0, E1, E1 - E0), 25 / 25 / 12 significant digits
TABLE = {
    1.0: ("0.2939806207900057834231696", "0.9313683814941134070210377", "0.637387760704"),
    1.2: ("0.3368636777229493861267753", "0.8688433924004602445389797", "0.531979714678"),
    1.4: ("0.4264582791799454119519323", "0.8320400997897741090340294", "0.40558182061"),
    1.6: ("0.566029710135415860616167",  "0.8316863159629969180743696", "0.265656605828"),
    1.8: ("0.7370511476128501330729846", "0.8721592732719079634024877", "0.135108125659"),
    2.0: ("0.9004067473103185036834499", "0.9482526911666733269612085", "0.0478459438564"),
    2.2: ("1.035239100257234518118374",  "1.04652184373727285535027",   "0.01128274348"),
    2.4: ("1.151301220726066549203709",  "1.153070453743408267513014",  "0.00176923301734"),
    2.6: ("1.260135254425878997365573",  "1.260317806228692210585289",  "0.000182551802813"),
    2.8: ("1.366250568001623264257758",  "1.366262695823299621519235",  "1.21278216764e-5"),
    3.0: ("1.470941955614045027971991",  "1.47094246090721761160078",   "5.05293172584e-7"),
    3.2: ("1.574676618695741604841647",  "1.574676631529444344359767",  "1.28337027395e-8"),
    3.4: ("1.677711817360142255492797",  "1.677711817553079362075796",  "1.92937106583e-10"),
    3.6: ("1.780218036181271898383697",  "1.780218036182937812394737",  "1.66591401104e-12"),
    3.8: ("1.882314915245556002728858",  "1.882314915245564015642645",  "8.01291378729e-15"),
    4.0: ("1.984089104859455965850582",  "1.984089104859455986667967",  "2.08173847742e-17"),
}

SWEEP = sorted(TABLE)


def e0(a):
    return float(TABLE[a][0])


def e1(a):
    return float(TABLE[a][1])


def gap(a):
    return float(TABLE[a][2])


def levels(a, N=160):
    """Regenerate one row: lowest level of each parity block of
    H = p^2/2 + (x^2 - a^2)^2/8 in N harmonic-oscillator states of
    frequency w = a, at 40 decimal digits. Returns (E0, E1) as mpf."""
    import mpmath as mp
    mp.mp.dps = 40
    a = mp.mpf(a)
    w = a
    M = N + 8
    X = {}
    for n in range(M - 1):
        v = mp.sqrt(mp.mpf(n + 1) / (2 * w))
        X[(n, n + 1)] = v
        X[(n + 1, n)] = v

    def mul(A, B):
        C = {}
        byrow = {}
        for (k, j), v in B.items():
            byrow.setdefault(k, []).append((j, v))
        for (i, k), u in A.items():
            for j, v in byrow.get(k, ()):
                C[(i, j)] = C.get((i, j), 0) + u * v
        return C

    X2 = mul(X, X)
    X4 = mul(X2, X2)
    out = []
    for par in (0, 1):
        idx = list(range(par, N, 2))
        m = len(idx)
        H = mp.zeros(m)
        for p, i in enumerate(idx):
            for q, j in enumerate(idx):
                h = X4.get((i, j), 0) / 8 - (a * a / 4 + w * w / 2) * X2.get((i, j), 0)
                if i == j:
                    h += w * (i + mp.mpf(1) / 2) + a ** 4 / 8
                H[p, q] = h
        E = mp.eigsy(H, eigvals_only=True)
        out.append(min(E))
    return out


if __name__ == "__main__":
    import sys
    for s in sys.argv[1:]:
        E0, E1 = levels(float(s))
        import mpmath as mp
        print(s, mp.nstr(E0, 25), mp.nstr(E1, 25), mp.nstr(E1 - E0, 12))
