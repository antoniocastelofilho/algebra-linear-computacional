import numpy as np


def minimum_degree(A):
    """Minimum degree ordering: eliminates, at each step,
    the vertex with the fewest neighbors in the graph."""
    S = A != 0
    n = S.shape[0]
    p = np.zeros(n, dtype=int)
    g = np.sum(S, axis=0).astype(float)  # degree + 1
    for k in range(n):
        j = np.argmin(g)
        p[k] = j
        S[j, j] = False
        v = np.flatnonzero(S[:, j])      # neighbors of j
        S[np.ix_(v, v)] = True
        S[j, :] = False
        S[:, j] = False
        g[v] = np.sum(S[:, v], axis=0)
        g[j] = np.inf                # j is eliminated
    return p
