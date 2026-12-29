from qr_householder import qr_householder
from subst_progressiva import subst_progressiva


def norma_minima(A, b):
    """Solução de menor norma de A x = b, com A m x n de
    posto m <= n, por QR de Householder de A^T."""
    m, n = A.shape
    Q, R = qr_householder(A.T)           # A^T = Q [R1; 0]
    y = subst_progressiva(R[:m, :m].T, b)  # R1^T y = b
    return Q[:, :m] @ y
