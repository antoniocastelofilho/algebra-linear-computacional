import numpy as np


def homogenea(R, t):
    """Matriz 4 x 4 que aplica a transformação linear R
    (3 x 3) e, em seguida, a translação t, em coordenadas
    homogêneas."""
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M
