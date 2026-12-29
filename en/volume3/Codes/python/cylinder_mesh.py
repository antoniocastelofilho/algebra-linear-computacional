import numpy as np


def cylinder_mesh(n):
    """Channel of 2.2 m by 0.41 m with a cylinder of
    radius 0.05 and center (0.2, 0.2). A ring of 4n x n
    quadrilaterals goes from the cylinder to the square of
    side 0.41, and a regular mesh covers the rest. Each
    quadrilateral becomes two triangles. Returns the
    points P and the vertices T."""
    H, c = 0.41, np.array([0.2, 0.2])
    s = np.linspace(0, H, n + 1)[:-1]
    z = 0 * s
    Q = np.concatenate([np.column_stack(v) for v in
            [(s, z), (z + H, s), (H - s, z + H), (z, H - s)]])
    d = Q - c
    C = c + 0.05 * d / np.linalg.norm(d, axis=1)[:, None]
    t = np.linspace(0, 1, n + 1) ** 1.6  # thin at cylinder
    P = [C + (Q - C) * a for a in t]
    m = round(0.8 * (2.2 - H) / H * n)
    x, y = np.meshgrid(np.linspace(H, 2.2, m + 1),
                       np.linspace(0, H, n + 1), indexing="ij")
    P.append(np.column_stack([x.ravel(), y.ravel()]))
    i, j = np.divmod(np.arange(4 * n * n), 4 * n)
    a, b = 4*n*i + j, 4*n*i + (j + 1) % (4*n)
    e, f = a + 4*n, b + 4*n
    T = [np.column_stack(v) for v in [(a, f, b), (a, e, f)]]
    a = np.arange(m * (n + 1))
    a = a[a % (n + 1) < n] + 4 * n * (n + 1)
    T += [np.column_stack([a, a + n + 1, a + n + 2]),
          np.column_stack([a, a + n + 2, a + 1])]
    P, T = np.round(np.concatenate(P), 12), np.concatenate(T)
    P, i = np.unique(P, axis=0, return_inverse=True)
    return P, i.ravel()[T]
