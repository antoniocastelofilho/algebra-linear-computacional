import scipy.sparse as sp

from rigid_interp import rigid_interp


def rigid_hierarchy(A, V, m, min_size):
    """Multigrid levels, as in hierarchy, where each P
    reproduces the columns of V on its level. The matrix
    has m unknowns per point."""
    levels = []
    while A.shape[0] > min_size:
        P, V = rigid_interp(A, V, m)
        levels.append((A, P))
        A = sp.csr_matrix(P.T @ A @ P)
        m = V.shape[1]
    levels.append((A.toarray(), None))
    return levels
