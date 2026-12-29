import numpy as np
import scipy.sparse as sp

from aggregate import aggregate


def rigid_interp(A, V, m, theta=0.05):
    """Smoothed aggregation that reproduces the columns of
    V, with m unknowns per point. Returns P and the matrix
    R, the vectors of the next level."""
    n, q = V.shape
    A = sp.csr_matrix(A)
    B = A.tobsr((m, m))              # one block per pair
    v = np.linalg.norm(B.data, axis=(1, 2))
    N = sp.csr_matrix((v, B.indices, B.indptr))
    d = 1 / np.sqrt(N.diagonal())
    N = sp.diags(d) @ N @ sp.diags(d)
    ag = aggregate(sp.csr_matrix(N > theta))
    rows = np.arange(n).reshape(-1, m)
    Q, R, L = [], [], []
    for k in range(ag.max() + 1):        # one aggregate
        i = rows[ag == k].flatten()
        Qk, Rk = np.linalg.qr(V[i])
        Q.append(Qk)
        R.append(Rk)
        L.append(i)
    T = sp.csr_matrix(sp.block_diag(Q))
    T = T[np.argsort(np.concatenate(L))]
    DA = sp.csr_matrix(sp.diags(1 / A.diagonal()) @ A)
    x = np.random.default_rng(0).random(n)
    for _ in range(15):                  # power method
        y = DA @ x
        rho = np.linalg.norm(y) / np.linalg.norm(x)
        x = y
    P = sp.csr_matrix(T - 1.2 / rho * (DA @ T))
    return P, np.vstack(R)
