import numpy as np


def homogeneous(R, t):
    """4 x 4 matrix that applies the linear map R (3 x 3)
    and then the translation t, in homogeneous
    coordinates."""
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M
