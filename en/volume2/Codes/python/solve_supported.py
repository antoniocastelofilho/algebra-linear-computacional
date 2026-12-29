import numpy as np

from scipy.linalg import cho_solve_banded, cholesky_banded


def solve_supported(K, F, m):
    """Solves K U = F, with the first m unknowns equal to
    zero, by banded Cholesky. F may have several columns,
    one for each load case."""
    A = K[m:, m:].tocoo()
    s = np.max(A.row - A.col)            # half-bandwidth
    B = np.zeros((s + 1, A.shape[0]))
    i = A.row >= A.col
    B[(A.row - A.col)[i], A.col[i]] = A.data[i]
    G = cholesky_banded(B, lower=True)   # only once
    U = np.zeros(F.shape)
    U[m:] = cho_solve_banded((G, True), F[m:])
    return U
