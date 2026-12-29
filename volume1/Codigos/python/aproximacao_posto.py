import numpy as np


def aproximacao_posto(A, k):
    """Melhor aproximação de posto k de A nas normas 2 e
    de Frobenius (SVD truncada): a soma de
    sigma_j u_j v_j^T, j = 1, ..., k."""
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
