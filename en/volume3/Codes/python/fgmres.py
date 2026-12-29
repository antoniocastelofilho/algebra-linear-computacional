import numpy as np


def fgmres(prod, solve, b, m, tol):
    """Flexible GMRES, starting from x = 0: solve(q, k) =
    M_k^{-1} q may change at each step k. Returns x and
    the list of the residual norms.
    """
    Q = np.zeros((len(b), m + 1))
    Z = np.zeros((len(b), m))
    H = np.zeros((m + 1, m))
    norms = [np.linalg.norm(b)]
    if norms[0] == 0:
        return Z[:, 0], norms            # b = 0
    Q[:, 0] = b / norms[0]
    d = np.zeros(m + 1)
    d[0] = norms[0]
    for k in range(m):
        Z[:, k] = solve(Q[:, k], k)
        r = prod(Z[:, k])
        for i in range(k + 1):
            H[i, k] = Q[:, i] @ r
            r = r - H[i, k] * Q[:, i]
        H[k+1, k] = np.linalg.norm(r)
        K = H[:k+2, :k+1]
        y = np.linalg.lstsq(K, d[:k+2], rcond=None)[0]
        norms.append(np.linalg.norm(d[:k+2] - K @ y))
        if norms[-1] <= tol * norms[0]:
            break
        Q[:, k+1] = r / H[k+1, k]
    return Z[:, :k+1] @ y, norms
