import numpy as np


def dam_mesh(n):
    """Mesh of the Koyna cross section: 3n layers of n
    quadrilaterals, each split into two triangles. Returns
    the points P and the vertices T of each triangle. The
    points are numbered by rows, from the base up."""
    y = np.concatenate([np.linspace(0, 66.5, 2*n + 1),
                        np.linspace(66.5, 103, n + 1)[1:]])
    b = np.interp(y, [0, 66.5, 103], [70, 19.25, 14.8])
    x = np.outer(b, np.arange(n + 1) / n)
    P = np.column_stack([x.flatten(), np.repeat(y, n + 1)])
    i = np.arange(3 * n * (n + 1))
    i = i[i % (n + 1) < n]       # lower left corners
    T = np.vstack([np.column_stack([i, i+1, i+n+2]),
                   np.column_stack([i, i+n+2, i+n+1])])
    return P, T
