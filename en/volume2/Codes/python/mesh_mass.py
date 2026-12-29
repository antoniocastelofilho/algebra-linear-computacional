import numpy as np


def mesh_mass(P, T, rho):
    """Diagonal of the mass matrix M of a mesh of
    triangles T, with density rho and thickness 1: each
    vertex gets one third of the mass of the triangle."""
    m = np.zeros(2 * len(P))
    for t in T:
        V = np.column_stack([np.ones(3), P[t]])
        a = np.linalg.det(V) / 2     # area
        m[2*t] += rho * a / 3        # horizontal
        m[2*t + 1] += rho * a / 3    # vertical
    return m
