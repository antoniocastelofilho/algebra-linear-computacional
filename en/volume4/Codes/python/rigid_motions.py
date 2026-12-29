import numpy as np


def rigid_motions(P):
    """The six rigid motions at the points P, three
    translations and three rotations, in orthonormal
    columns. The unknowns of point i are 3i, 3i+1 and
    3i+2.
    """
    R = np.zeros((3*len(P), 6))
    x, y, z = (P - P.mean(0)).T
    for i in range(3):
        R[i::3, i] = 1
    R[0::3, 3], R[1::3, 3] = -y, x
    R[1::3, 4], R[2::3, 4] = -z, y
    R[2::3, 5], R[0::3, 5] = -x, z
    return np.linalg.qr(R)[0]
