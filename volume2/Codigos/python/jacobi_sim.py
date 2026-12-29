import numpy as np


def jacobi_sim(A, tol):
    """Q^T A Q = diag(d), pelo método cíclico de Jacobi;
    varr é o número de varreduras."""
    A = np.array(A, float)
    n = len(A)
    Q = np.eye(n)
    for varr in range(1, 51):
        girou = False
        for p in range(n-1):
            for q in range(p+1, n):
                limite = tol*np.sqrt(abs(A[p, p]*A[q, q]))
                if abs(A[p, q]) > limite:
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
                    girou = True
        if not girou:
            break
    return np.diag(A).copy(), Q, varr
