from qr_householder import qr_householder
from forward_subst import forward_subst


def minimum_norm(A, b):
    """Minimum-norm solution of A x = b, with A m x n of
    rank m <= n, by Householder QR of A^T."""
    m, n = A.shape
    Q, R = qr_householder(A.T)           # A^T = Q [R1; 0]
    y = forward_subst(R[:m, :m].T, b)  # R1^T y = b
    return Q[:, :m] @ y
