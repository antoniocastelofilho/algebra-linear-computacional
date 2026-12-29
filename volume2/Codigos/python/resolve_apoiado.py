import numpy as np

from scipy.linalg import cho_solve_banded, cholesky_banded


def resolve_apoiado(K, F, m):
    """Resolve K U = F, com as m primeiras incógnitas
    nulas, por Cholesky em banda. F pode ter várias
    colunas, uma para cada carregamento."""
    A = K[m:, m:].tocoo()
    s = np.max(A.row - A.col)            # semibanda
    B = np.zeros((s + 1, A.shape[0]))
    i = A.row >= A.col
    B[(A.row - A.col)[i], A.col[i]] = A.data[i]
    G = cholesky_banded(B, lower=True)   # uma vez
    U = np.zeros(F.shape)
    U[m:] = cho_solve_banded((G, True), F[m:])
    return U
