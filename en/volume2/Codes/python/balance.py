import numpy as np


def balance(A):
    """B = D^{-1} A D, with D = diag(d) and each d[k] a
    power of 2."""
    B = np.array(A, float)
    n = len(B)
    d = np.ones(n)
    changed = True
    while changed:
        changed = False
        for k in range(n):
            j = np.arange(n) != k
            c = np.linalg.norm(B[j, k])
            r = np.linalg.norm(B[k, j])
            if c > 0 and r > 0:
                f = 2.0**np.round(np.log2(r/c)/2)
                if (c*f)**2 + (r/f)**2 < 0.95*(c*c + r*r):
                    B[:, k] *= f
                    B[k, :] /= f
                    d[k] *= f
                    changed = True
    return B, d
