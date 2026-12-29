import numpy as np


def iter_subespacos(A, Q, kmax):
    """Iteração de subespaços; Q tem colunas
    ortonormais."""
    for k in range(kmax):
        Q, _ = np.linalg.qr(A @ Q)
    return Q, Q.T @ A @ Q
