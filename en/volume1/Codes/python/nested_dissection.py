import numpy as np


def nested_dissection(V):
    """Nested dissection ordering of a rectangular grid;
    V[i, j] is the number of the vertex at position (i,
    j)."""
    if V.shape[0] > V.shape[1]:
        V = V.T
    n = V.shape[1]
    if n <= 2:
        return V.flatten(order='F')
    m = (n - 1) // 2             # separator column
    return np.concatenate([nested_dissection(V[:, :m]),
                           nested_dissection(V[:, m+1:]),
                           V[:, m]])
