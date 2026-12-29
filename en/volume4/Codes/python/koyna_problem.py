"""System of the Koyna dam in three dimensions. Here the
height is the third coordinate and y runs along the axis."""
import numpy as np
from mesh_3d import mesh_3d
from stiffness_3d import stiffness_3d


def problem(n, L=100., Yr=0.5, mass=False, rock=70.):
    """Stiffness A, forces b (weight and water at 91.75
    m), free points, unknown of the crest and total
    weight. With mass=True, also the mass matrix. Yr is
    the Young modulus of the rock relative to that of the
    concrete.
    """
    P, H, r = mesh_3d(n, L, rock)
    Y = np.where(r, Yr*31027e6, 31027e6)
    rho = np.where(r, 0., 2643.)
    K = stiffness_3d(P, H, Y, rho=rho if mass else 0.)
    if mass:
        K, M = K
    f = np.zeros(3*len(P))
    # weight: 2x2x2 Gauss points in each hexahedron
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
    weight = -f.sum()
    # water: faces with x = 0, above the base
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
    fixed = ((P[:, 2] <= -rock + 1e-6)
             | (P[:, 0] <= -rock + 1e-6)
             | (P[:, 0] >= 70 + rock - 1e-6))
    k = np.flatnonzero(np.repeat(~fixed, 3))
    A = K[k][:, k]
    A.sort_indices()
    Q = P[~fixed]
    c = np.argmin(abs(Q[:, 2] - 103) + abs(Q[:, 0]))
    out = [A, f[k], Q, 3*c, weight]
    return out + [M[k][:, k]] if mass else out
