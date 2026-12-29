import numpy as np

from householder import householder


def qr_pivo_colunas(A):
    """Decomposição QR com pivoteamento de colunas: a cada
    passo, a coluna de maior norma vai para a posição k.
    Devolve Q, R e p, com A[:, p] = Q R."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    Q = np.eye(m)
    p = np.arange(n)
    for k in range(min(m, n)):
        j = k + np.argmax(np.sum(R[k:, k:]**2, axis=0))
        R[:, [k, j]] = R[:, [j, k]]          # R T_{k,j}
        p[[k, j]] = p[[j, k]]
        v, alfa = householder(R[k:, k])
        if k < m - 1 and np.linalg.norm(v) > 0:
            beta = 2 / (v @ v)
            R[k:, :] -= beta * np.outer(v, v @ R[k:, :])
            Q[:, k:] -= beta * np.outer(Q[:, k:] @ v, v)
    return Q, R, p
