"""Sistema da barragem de Koyna em três dimensões. Aqui a
altura é a terceira coordenada e y corre ao longo do eixo."""
import numpy as np
from malha_3d import malha_3d
from rigidez_3d import rigidez_3d


def problema(n, L=100., Yr=0.5, massa=False, rocha=70.):
    """Rigidez A, forças b (peso e água a 91,75 m), pontos
    livres, incógnita da crista e peso total. Com massa=True,
    também a matriz de massa. Yr é o módulo de Young da rocha
    em relação ao do concreto.
    """
    P, H, r = malha_3d(n, L, rocha)
    Y = np.where(r, Yr*31027e6, 31027e6)
    rho = np.where(r, 0., 2643.)
    K = rigidez_3d(P, H, Y, rho=rho if massa else 0.)
    if massa:
        K, M = K
    f = np.zeros(3*len(P))
    # peso: 2x2x2 pontos de Gauss em cada hexaedro
    s = 3**-0.5
    v = np.array([[i, j, k] for k in (-1, 1)
                  for j in (-1, 1) for i in (-1, 1)])
    X = P[H]
    for g in v*s:
        t = 1 + g*v
        N = t.prod(1)/8
        G = v/8*np.column_stack([t[:, 1]*t[:, 2],
                                 t[:, 0]*t[:, 2],
                                 t[:, 0]*t[:, 1]])
        w = np.linalg.det(np.einsum("ai,eaj->eij", G, X))
        q = -9.81*rho*w
        np.add.at(f, 3*H + 2, q[:, None]*N)
    peso = -f.sum()
    # água: faces com x = 0, acima da base
    i = [0, 2, 4, 6]
    F = H[(abs(X[:, i, 0]) < 1e-9).all(1) & ~r][:, i]
    Q = P[F]
    dy = Q[:, 1, 1] - Q[:, 0, 1]
    dz = Q[:, 2, 2] - Q[:, 0, 2]
    for a in (-s, s):
        for b in (-s, s):
            N = np.array([(1 - a)*(1 - b), (1 + a)*(1 - b),
                          (1 - a)*(1 + b), (1 + a)*(1 + b)])/4
            z = Q[:, 0, 2] + dz*(1 + b)/2
            q = 9810*np.maximum(91.75 - z, 0)*dy*dz/4
            np.add.at(f, 3*F, q[:, None]*N)
    fixo = ((P[:, 2] <= -rocha + 1e-6)
            | (P[:, 0] <= -rocha + 1e-6)
            | (P[:, 0] >= 70 + rocha - 1e-6))
    k = np.flatnonzero(np.repeat(~fixo, 3))
    A = K[k][:, k]
    A.sort_indices()
    Q = P[~fixo]
    c = np.argmin(abs(Q[:, 2] - 103) + abs(Q[:, 0]))
    sai = [A, f[k], Q, 3*c, peso]
    return sai + [M[k][:, k]] if massa else sai
