import numpy as np


def lu_pivot(A):
    """Decomposition PA = LU with partial pivoting.
    Returns L, U, and the vector p, with A[p, :] = L U."""
    A = np.array(A, dtype=float)
    n = A.shape[0]
    p = np.arange(n)
    for k in range(n - 1):
        r = k + np.argmax(np.abs(A[k:, k]))
        A[[k, r], :] = A[[r, k], :]            # T_{k,r} A
        p[[k, r]] = p[[r, k]]
        if A[k, k] != 0:
            A[k+1:, k] /= A[k, k]
            A[k+1:, k+1:] -= np.outer(A[k+1:, k],
                                      A[k, k+1:])
    return np.tril(A, -1) + np.eye(n), np.triu(A), p
