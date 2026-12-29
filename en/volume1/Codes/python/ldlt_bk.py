import numpy as np


def ldlt_bk(A):
    """Decomposition PAP^T = L D L^T, with A symmetric and
    D block diagonal, 1x1 and 2x2 (Bunch-Kaufman). Returns
    L, D, and p, with A[np.ix_(p, p)] = L D L^T."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    p = np.arange(n)
    L = np.eye(n)
    D = np.zeros((n, n))
    alpha = (1 + np.sqrt(17)) / 8
    k = 0
    while k < n:
        s, r = 1, k                      # 1x1, no swap
        if k < n - 1:
            i = k + 1 + np.argmax(np.abs(A[k+1:, k]))
            eta = abs(A[i, k])
            if abs(A[k, k]) < alpha * eta:
                col = np.abs(A[k:, i])
                col[i-k] = 0             # drops a_{i,i}
                omega = np.max(col)
                if abs(A[k, k]) * omega < alpha * eta**2:
                    r = i            # 1x1, with swap, or
                    if abs(A[i, i]) < alpha * omega:
                        s = 2        # 2x2
        j = k + s - 1
        A[[j, r], :] = A[[r, j], :]      # T_{j,r} A
        A[:, [j, r]] = A[:, [r, j]]      # A T_{j,r}
        L[[j, r], :k] = L[[r, j], :k]
        p[[j, r]] = p[[r, j]]
        K, I = slice(k, k + s), slice(k + s, n)
        D[K, K] = A[K, K]
        if np.any(D[K, K]):
            # W = C E^{-1} and S = B - C E^{-1} C^T
            W = np.linalg.solve(D[K, K], A[I, K].T).T
            L[I, K] = W
            S = A[I, I] - W @ A[I, K].T
            # copies the lower triangle: exact symmetry
            A[I, I] = np.tril(S) + np.tril(S, -1).T
        k += s
    return L, D, p
