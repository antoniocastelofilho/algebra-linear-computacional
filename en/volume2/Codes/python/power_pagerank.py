import numpy as np


def power_pagerank(L, alpha, tol):
    """L[i,j] = 1 if page j points to page i."""
    n = L.shape[0]
    c = L.sum(axis=0)       # outgoing links of each page
    c[c == 0] = 1
    x = np.ones(n)/n
    for k in range(1, 1001):
        y = alpha*(L @ (x/c))
        y = y + (1 - y.sum())/n    # jumps and no links
        d = abs(y - x).sum()
        x = y
        if d <= tol*(1 - alpha)/alpha:
            break
    return x, k
