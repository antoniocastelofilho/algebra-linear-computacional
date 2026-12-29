import numpy as np


def random_svd(X, k, p=10, q=1, seed=0):
    """Approximates the k largest singular values of X and
    their vectors, with k + p random columns and q steps
    of the power method. Returns U, s and V^T.
    """
    g = np.random.default_rng(seed)
    Y = X @ g.standard_normal((X.shape[1], k + p))
    Q = np.linalg.qr(Y)[0]
    for _ in range(q):
        Z = np.linalg.qr(X.T @ Q)[0]
        Q = np.linalg.qr(X @ Z)[0]
    U, s, Vt = np.linalg.svd(Q.T @ X, full_matrices=False)
    return Q @ U[:, :k], s[:k], Vt[:k]
