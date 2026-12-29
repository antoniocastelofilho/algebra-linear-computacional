import numpy as np


def triangulo_elastico(X, C):
    """Rigidez K_e = a B^T C B de um triângulo elástico de
    espessura 1, com vértices nas linhas de X. Devolve
    K_e, a matriz C B, que dá as tensões, e a área a."""
    V = np.column_stack([np.ones(3), X])
    a = np.linalg.det(V) / 2
    g = np.linalg.inv(V)[1:]     # gradientes das phi_i
    B = np.zeros((3, 6))
    B[0, 0::2] = g[0]            # u_x
    B[1, 1::2] = g[1]            # v_y
    B[2, 0::2] = g[1]            # u_y + v_x
    B[2, 1::2] = g[0]
    return a * B.T @ C @ B, C @ B, a
