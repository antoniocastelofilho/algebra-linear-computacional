import numpy as np


def forcas_barragem(P, T, peso, h):
    """Forças nos pontos da malha: peso próprio, em kN/m^3, e
    pressão da água na face x = 0, com nível h, em metros."""
    f = np.zeros(2 * len(P))
    for t in T:
        V = np.column_stack([np.ones(3), P[t]])
        a = np.linalg.det(V) / 2         # área
        f[2*t + 1] -= peso * a / 3
    m = np.flatnonzero(P[:, 0] == 0)     # face de montante
    y = P[m, 1]
    q = 9.81 * np.maximum(h - y, 0)      # pressão
    for k in range(len(m) - 1):
        d = y[k+1] - y[k]
        f[2*m[k]] += d * (2*q[k] + q[k+1]) / 6
        f[2*m[k+1]] += d * (q[k] + 2*q[k+1]) / 6
    return f
