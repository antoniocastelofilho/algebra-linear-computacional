import numpy as np
import scipy.sparse as sp

from elastic_brick import elastic_brick


def assemble_bricks(P, T, Y, nu):
    """Stiffness matrix K of a mesh of bricks, with
    Young's modulus Y[e]. The unknowns of point i are 3i,
    3i+1, and 3i+2. Assembles 20000 bricks at a time."""
    N = 3 * len(P)
    K = sp.csr_matrix((N, N))
    for k in range(0, len(T), 20000):
        t = T[k:k+20000]
        Ke = elastic_brick(P[t], Y[k:k+20000], nu)[0]
        g = (3 * t[:, :, None] + np.arange(3)).reshape(-1, 24)
        i, j = np.repeat(g, 24, axis=1), np.tile(g, 24)
        K += sp.csr_matrix((Ke.ravel(), (i.ravel(), j.ravel())),
                           (N, N))
    return K
