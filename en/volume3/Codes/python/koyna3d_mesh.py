import numpy as np


def koyna3d_mesh(n):
    """Stretch of 100 m of the Koyna dam on a block of
    rock, in bricks of side close to 70/n. Returns the
    points P, with coordinates x, y (height), and z (along
    the dam), and the vertices T of each brick."""
    h = 70 / n
    k1, k2, m = round(66.5/h), round(36.5/h), round(100/h)
    x = h * np.arange(-n, 2*n + 1)
    y = np.concatenate([h * np.arange(-n, 0),
                        np.linspace(0, 66.5, k1 + 1),
                        np.linspace(66.5, 103, k2 + 1)[1:]])
    z = np.linspace(0, 100, m + 1)
    y, x, z = np.meshgrid(y, x, z, indexing="ij")
    b = np.interp(y, [0, 66.5, 103], [70, 19.25, 14.8])
    P = np.stack([x*b/70, y, z], axis=-1).reshape(-1, 3)
    c = np.arange(x.size).reshape(x.shape)[:-1, :-1, :-1]
    j, i, _ = np.indices(c.shape)
    c = c[(j < n) | ((i >= n) & (i < 2*n))]  # rock or wall
    dx, dy = m + 1, (3*n + 1) * (m + 1)
    v = [r + s + t for t in (0, 1) for s in (0, dy)
         for r in (0, dx)]
    T = c[:, None] + np.array(v)
    used, T = np.unique(T, return_inverse=True)
    return P[used], T.reshape(-1, 8)
