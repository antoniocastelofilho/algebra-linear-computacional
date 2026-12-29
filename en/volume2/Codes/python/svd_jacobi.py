import numpy as np


def svd_jacobi(A, tol):
    """A = U diag(s) V^T, by rotations on the columns of
    A, which must have rank n; sweep is the number of
    sweeps."""
    A = np.array(A, float)
    n = A.shape[1]
    V = np.eye(n)
    for sweep in range(1, 61):
        rotated = False
        for p in range(n-1):
            for q in range(p+1, n):
                i = [p, q]
                (a, g), (_, b) = A[:, i].T @ A[:, i]
                if abs(g) > tol*np.sqrt(a*b):
                    z = (b - a)/(2*g)
                    t = 1/(abs(z) + np.sqrt(1 + z*z))
                    if z >= 0:
                        t = -t
                    c = 1/np.sqrt(1 + t*t)
                    G = c*np.array([[1, t], [-t, 1]])
                    A[:, i] = A[:, i] @ G.T
                    V[:, i] = V[:, i] @ G.T
                    rotated = True
        if not rotated:
            break
    s = np.linalg.norm(A, axis=0)
    j = np.argsort(-s)
    return A[:, j]/s[j], s[j], V[:, j], sweep
