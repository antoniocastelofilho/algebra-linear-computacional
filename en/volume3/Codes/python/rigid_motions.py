import numpy as np


def rigid_motions(P):
    """The six rigid motions of the points P, one per
    column: three translations and three rotations. Point
    i has the unknowns 3i, 3i+1, and 3i+2."""
    V = np.zeros((3 * len(P), 6))
    x, y, z = (P - P.mean(axis=0)).T
    for i in range(3):
        V[i::3, i] = 1
    V[0::3, 3], V[1::3, 3] = -y, x       # about z
    V[1::3, 4], V[2::3, 4] = -z, y       # about x
    V[2::3, 5], V[0::3, 5] = -x, z       # about y
    return V
