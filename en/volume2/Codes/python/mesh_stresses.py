import numpy as np
from elastic_triangle import elastic_triangle


def mesh_stresses(P, T, C, U):
    """Stresses in the triangles T, with C the Hooke
    matrix. U has one displacement vector per column, and
    S[t, :, j] holds sigma_x, sigma_y, and tau in triangle
    t."""
    S = np.zeros((len(T), 3, U.shape[1]))
    for k, t in enumerate(T):
        g = np.column_stack([2*t, 2*t + 1]).flatten()
        S[k] = elastic_triangle(P[t], C)[1] @ U[g]
    return S
