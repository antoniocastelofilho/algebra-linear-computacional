import numpy as np


def sym_jacobi(A, tol):
    """Q^T A Q = diag(d), by the cyclic Jacobi method;
    sweep is the number of sweeps."""
    A = np.array(A, float)
    n = len(A)
    Q = np.eye(n)
    for sweep in range(1, 51):
        rotated = False
        for p in range(n-1):
            for q in range(p+1, n):
                limit = tol*np.sqrt(abs(A[p, p]*A[q, q]))
                if abs(A[p, q]) > limit:
                    z = (A[q, q] - A[p, p])/(2*A[p, q])
                    t = 1/(abs(z) + np.sqrt(1 + z*z))
                    if z >= 0:
                        t = -t
                    c = 1/np.sqrt(1 + t*t)
                    G = c*np.array([[1, t], [-t, 1]])
                    i = [p, q]
                    A[i, :] = G @ A[i, :]
                    A[:, i] = A[:, i] @ G.T
                    A[p, q] = A[q, p] = 0
                    Q[:, i] = Q[:, i] @ G.T
                    rotated = True
        if not rotated:
            break
    return np.diag(A).copy(), Q, sweep
