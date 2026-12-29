import numpy as np


def tijolo_elastico(X, Y, nu):
    """Rigidez de tijolos elásticos de oito vértices, os
    X[e, k], com módulo de Young Y[e] e coeficiente nu.
    Devolve K_e = integral de B^T C B, com 8 pontos de
    Gauss, e C B no centro, que dá as tensões."""
    s = np.array([[i, j, k] for k in (-1, 1)
                  for j in (-1, 1) for i in (-1, 1)])
    C = np.diag([1 - nu] * 3 + [0.5 - nu] * 3)
    C[:3, :3] += nu * (1 - np.eye(3))
    C /= (1 + nu) * (1 - 2 * nu)         # com Y = 1
    K = np.zeros((len(X), 24, 24))
    for p in [*s / np.sqrt(3), np.zeros(3)]:
        q = 1 + s * p                # derivadas no cubo
        d = s * q[:, [1, 0, 0]] * q[:, [2, 2, 1]] / 8
        J = np.einsum("ki,ekj->eij", d, X)
        g = np.linalg.solve(J, np.array([d.T] * len(X)))
        B = np.zeros((len(X), 6, 24))
        for i in range(3):               # alongamentos
            B[:, i, i::3] = g[:, i]
            j = (i + 1) % 3              # cisalhamentos
            B[:, 3 + i, i::3] = g[:, j]
            B[:, 3 + i, j::3] = g[:, i]
        S = Y[:, None, None] * (C @ B)
        if p.any():
            a = np.linalg.det(J)[:, None, None]
            K += a * (B.transpose(0, 2, 1) @ S)
    return K, S
