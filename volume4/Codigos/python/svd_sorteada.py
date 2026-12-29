import numpy as np


def svd_sorteada(X, k, p=10, q=1, semente=0):
    """Aproxima os k maiores valores singulares de X e
    os seus vetores, com k + p colunas sorteadas e q
    passos do método das potências. Devolve U, s e V^T.
    """
    g = np.random.default_rng(semente)
    Y = X @ g.standard_normal((X.shape[1], k + p))
    Q = np.linalg.qr(Y)[0]
    for _ in range(q):
        Z = np.linalg.qr(X.T @ Q)[0]
        Q = np.linalg.qr(X @ Z)[0]
    U, s, Vt = np.linalg.svd(Q.T @ X, full_matrices=False)
    return Q @ U[:, :k], s[:k], Vt[:k]
