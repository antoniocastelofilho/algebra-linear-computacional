import numpy as np

from qr_householder import qr_householder
from subst_progressiva import subst_progressiva
from mq_householder import mq_householder


def mq_restricoes(A, b, C, d):
    """Resolve min ||A x - b||_2 sujeito a C x = d, com
    C p x n de posto p < n e Nuc(A) e Nuc(C) com
    interseção nula."""
    p, n = C.shape
    Q, R = qr_householder(C.T)           # C^T = Q [R1; 0]
    y = subst_progressiva(R[:p, :p].T, d)  # R1^T y = d
    B = A @ Q                    # reflexões nas colunas
    z = mq_householder(B[:, p:], b - B[:, :p] @ y)
    return Q @ np.concatenate([y, z])
