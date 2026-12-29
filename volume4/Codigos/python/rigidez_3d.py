import numpy as np
import scipy.sparse as sp


def rigidez_3d(P, H, Y, nu=0.15, rho=0.):
    """Matrizes de rigidez e de massa de uma malha de
    hexaedros com 8 vértices. Y e rho são o módulo de Young e
    a densidade em cada hexaedro.
    """
    s = np.array([-1, 1])/3**0.5         # pontos de Gauss
    v = np.array([[i, j, k] for k in (-1, 1)
                  for j in (-1, 1) for i in (-1, 1)])
    m = 3*len(P)
    K = M = sp.csr_array((m, m))
    for e in np.array_split(np.arange(len(H)), len(H)//40000 + 1):
        X, D = P[H[e]], np.zeros((len(e), 24, 24))
        E = np.zeros((len(e), 8, 8))
        for g in [np.array([a, b, c]) for a in s for b in s
                  for c in s]:
            t = 1 + g*v
            N = t.prod(1)/8
            G = v/8*np.column_stack([t[:, 1]*t[:, 2],
                t[:, 0]*t[:, 2], t[:, 0]*t[:, 1]])
            J = np.einsum("ai,eaj->eij", G, X)
            w = np.linalg.det(J)
            G = np.linalg.solve(J, np.broadcast_to(G.T,
                                (len(e), 3, 8)))
            B = np.zeros((len(e), 6, 24))
            for i in range(3):
                B[:, i, i::3] = G[:, i]
            for k, (i, j) in enumerate([(0, 1), (1, 2), (0, 2)]):
                B[:, 3 + k, i::3] = G[:, j]
                B[:, 3 + k, j::3] = G[:, i]
            C = np.diag([1 - 2*nu]*3 + [0.5 - nu]*3)
            C[:3, :3] += nu
            C = C/((1 + nu)*(1 - 2*nu))
            D += (Y[e]*w)[:, None, None]*(
                B.transpose(0, 2, 1) @ (C @ B))
            E += w[:, None, None]*np.outer(N, N)
        q = (3*H[e][:, :, None] + np.arange(3)).reshape(-1, 24)
        i, j = np.repeat(q, 24, 1).ravel(), np.tile(q, 24).ravel()
        K = K + sp.csr_array((D.ravel(), (i, j)), (m, m))
        if np.any(rho):
            r = np.broadcast_to(rho, len(H))[e]
            E = np.kron(E*r[:, None, None], np.eye(3)) 
            M = M + sp.csr_array((E.ravel(), (i, j)), (m, m))
    return (K, M) if np.any(rho) else K
