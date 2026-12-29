import numpy as np


def forcas_koyna3d(P, T, peso, h):
    """Forças nos pontos da malha: peso do concreto, em
    kN/m^3, e pressão da água na face x = 0, com nível h,
    em metros. A rocha entra sem peso."""
    f = np.zeros((len(P), 3))
    s = np.array([[i, j, k] for k in (-1, 1)
                  for j in (-1, 1) for i in (-1, 1)])
    muro = T[P[T][:, :, 1].min(axis=1) > -1e-9]
    X = P[muro]
    for p in s / np.sqrt(3):             # pontos de Gauss
        q = 1 + s * p
        d = s * q[:, [1, 0, 0]] * q[:, [2, 2, 1]] / 8
        a = np.linalg.det(np.einsum("ki,ekj->eij", d, X))
        N = q.prod(axis=1) / 8
        np.add.at(f[:, 1], muro, -peso * np.outer(a, N))
    F = muro[np.abs(X[:, 0, 0]) < 1e-9][:, [0, 2, 4, 6]]
    X = P[F]                             # face de montante
    a = (X[:, 1, 1] - X[:, 0, 1]) * (X[:, 2, 2] - X[:, 0, 2])
    s = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]])
    for p in s / np.sqrt(3):
        N = (1 + s * p).prod(axis=1) / 4
        q = 9.81 * np.maximum(h - X[:, :, 1] @ N, 0)
        np.add.at(f[:, 0], F, np.outer(a * q / 4, N))
    return f.flatten()
