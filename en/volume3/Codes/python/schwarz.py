import numpy as np


def schwarz(A, sets):
    """Additive Schwarz: returns the function that takes r
    to sum_i W_i (W_i^T A W_i)^{-1} W_i^T r, where W_i
    are the columns of I with indices in sets[i].
    """
    G = [np.linalg.cholesky(A[np.ix_(S, S)])
         for S in sets]

    def solve(r):
        z = np.zeros(len(r))
        for S, Gi in zip(sets, G):
            y = np.linalg.solve(Gi, r[S])
            z[S] += np.linalg.solve(Gi.T, y)
        return z

    return solve
