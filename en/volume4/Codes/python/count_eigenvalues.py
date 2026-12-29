import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as ssl


def count_eigenvalues(A, tau):
    """Number of eigenvalues of A, sparse symmetric, less
    than tau: that of negative pivots of A - tau I (law of
    inertia). Uses P (A - tau I) P^T = L U, without
    further interchanges.
    """
    I = sp.eye_array(A.shape[0])
    B = sp.csc_array(A - tau * I)
    F = ssl.splu(B, permc_spec="MMD_AT_PLUS_A",
                 diag_pivot_thresh=0.0,
                 options=dict(SymmetricMode=True))
    if not np.array_equal(F.perm_r, F.perm_c):
        raise ValueError("interchanges found; change tau")
    return int(np.sum(F.U.diagonal() < 0))
