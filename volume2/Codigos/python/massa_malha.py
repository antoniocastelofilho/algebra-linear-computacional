import numpy as np


def massa_malha(P, T, rho):
    """Diagonal da matriz de massa M de uma malha de
    triângulos T, com densidade rho e espessura 1: cada
    vértice recebe um terço da massa do triângulo."""
    m = np.zeros(2 * len(P))
    for t in T:
        V = np.column_stack([np.ones(3), P[t]])
        a = np.linalg.det(V) / 2     # área
        m[2*t] += rho * a / 3        # horizontal
        m[2*t + 1] += rho * a / 3    # vertical
    return m
