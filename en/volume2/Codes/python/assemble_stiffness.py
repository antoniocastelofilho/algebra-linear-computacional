import numpy as np

from elastic_triangle import elastic_triangle
from scipy.sparse import csc_matrix


def assemble_stiffness(P, T, C):
    """Stiffness matrix K, the sum of the stiffnesses K_e
    of the triangles T, with vertices in the rows of P.
    The unknowns of point i are 2i (horizontal) and 2i+1
    (vertical)."""
    i, j, v = [], [], []
    for t in T:
        Ke = elastic_triangle(P[t], C)[0]
        g = np.column_stack([2*t, 2*t + 1]).flatten()
        i.append(np.repeat(g, 6))        # Z_e^T K_e Z_e
        j.append(np.tile(g, 6))
        v.append(Ke.flatten())
    i, j, v = map(np.concatenate, (i, j, v))
    N = 2 * len(P)
    return csc_matrix((v, (i, j)), (N, N))   # sums it all
