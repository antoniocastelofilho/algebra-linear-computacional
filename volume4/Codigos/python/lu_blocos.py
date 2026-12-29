import numpy as np
from scipy.linalg import solve_triangular


def lu_blocos(A, b):
    """P A = L U em blocos de b colunas. Devolve L e U
    em um só arranjo e a permutação p, com A[p] = L U.
    """
    A = np.array(A, dtype=float)
    n = A.shape[0]
    p = np.arange(n)
    for j in range(0, n, b):
        f = min(j + b, n)
        for k in range(j, f):  # painel
            r = k + np.argmax(np.abs(A[k:, k]))
            A[[k, r]] = A[[r, k]]        # T_{k,r} A
            p[[k, r]] = p[[r, k]]
            if A[k, k] == 0:
                raise ValueError(f"pivô nulo: {k}")
            A[k+1:, k] /= A[k, k]
            v = A[k, k+1:f]
            A[k+1:, k+1:f] -= np.outer(A[k+1:, k], v)
        if f < n:
            A[j:f, f:] = solve_triangular(
                A[j:f, j:f], A[j:f, f:], lower=True,
                unit_diagonal=True)      # U_12
            A[f:, f:] -= A[f:, j:f] @ A[j:f, f:]
    return A, p
