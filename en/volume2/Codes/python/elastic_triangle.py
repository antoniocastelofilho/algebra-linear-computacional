import numpy as np


def elastic_triangle(X, C):
    """Stiffness K_e = a B^T C B of an elastic triangle of
    thickness 1, with vertices in the rows of X. Returns
    K_e, the matrix C B, which gives the stresses, and the
    area a."""
    V = np.column_stack([np.ones(3), X])
    a = np.linalg.det(V) / 2
    g = np.linalg.inv(V)[1:]     # gradients of the phi_i
    B = np.zeros((3, 6))
    B[0, 0::2] = g[0]            # u_x
    B[1, 1::2] = g[1]            # v_y
    B[2, 0::2] = g[1]            # u_y + v_x
    B[2, 1::2] = g[0]
    return a * B.T @ C @ B, C @ B, a
