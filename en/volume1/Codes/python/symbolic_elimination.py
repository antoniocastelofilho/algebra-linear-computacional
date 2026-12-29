import numpy as np


def symbolic_elimination(A):
    """Number of nonzero entries, below the diagonal, in
    each column of the Cholesky factor of A. Uses only the
    zero pattern of A."""
    S = A != 0
    n = S.shape[0]
    c = np.zeros(n, dtype=int)
    for k in range(n):
        v = k + 1 + np.flatnonzero(S[k+1:, k])
        c[k] = len(v)                # active neighbors
        S[np.ix_(v, v)] = True       # pairwise connected
    return c
