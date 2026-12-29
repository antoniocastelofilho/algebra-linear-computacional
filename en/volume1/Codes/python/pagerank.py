import numpy as np

from solve_plu import solve_plu


def pagerank(L, alpha):
    """PageRank of the graph with l_{i,j} = 1 if j points
    to i. Solves (I - alpha P) x = (1 - alpha)/n 1, with P
    column stochastic."""
    n = L.shape[0]
    P = np.zeros((n, n))
    for j in range(n):
        s = np.sum(L[:, j])
        if s > 0:
            P[:, j] = L[:, j] / s    # follows a link of j
        else:
            P[:, j] = 1 / n          # no links: jumps
    A = np.eye(n) - alpha * P       # column dominant
    b = (1 - alpha) / n * np.ones(n)
    return solve_plu(A, b)
