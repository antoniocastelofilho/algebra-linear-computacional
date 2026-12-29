import numpy as np
from triangulo_elastico import triangulo_elastico


def tensoes_malha(P, T, C, U):
    """Tensões nos triângulos T, com C a matriz de Hooke. U
    tem um vetor de deslocamentos por coluna, e S[t, :, j]
    contém sigma_x, sigma_y e tau no triângulo t."""
    S = np.zeros((len(T), 3, U.shape[1]))
    for k, t in enumerate(T):
        g = np.column_stack([2*t, 2*t + 1]).flatten()
        S[k] = triangulo_elastico(P[t], C)[1] @ U[g]
    return S
