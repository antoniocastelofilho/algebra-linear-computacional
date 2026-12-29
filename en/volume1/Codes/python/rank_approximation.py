import numpy as np


def rank_approximation(A, k):
    """Best rank-k approximation of A in the 2-norm and
    the Frobenius norm (truncated SVD): the sum of sigma_j
    u_j v_j^T, j = 1, ..., k."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
