import numpy as np


def subspace_iter(A, Q, kmax):
    """Subspace iteration; Q has orthonormal columns."""
    for k in range(kmax):
        Q, _ = np.linalg.qr(A @ Q)
    return Q, Q.T @ A @ Q
