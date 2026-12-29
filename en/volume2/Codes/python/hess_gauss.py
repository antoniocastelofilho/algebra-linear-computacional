import numpy as np


def hess_gauss(A):
    """Upper Hessenberg H = S^{-1} A S, by Gauss
    transformations with pivoting."""
    H = np.array(A, float)
    n = len(H)
    S = np.eye(n)
    for k in range(n-2):
        p = k + 1 + np.argmax(abs(H[k+1:, k]))
        if H[p, k] != 0:
            # swaps rows and columns k+1 and p
            H[[k+1, p], :] = H[[p, k+1], :]
            H[:, [k+1, p]] = H[:, [p, k+1]]
            S[:, [k+1, p]] = S[:, [p, k+1]]
            l = H[k+2:, k] / H[k+1, k]
            H[k+2:, k:] -= np.outer(l, H[k+1, k:])
            # the column step does not change column k
            H[:, k+1] += H[:, k+2:] @ l
            S[:, k+1] += S[:, k+2:] @ l
            H[k+2:, k] = 0
    return H, S
