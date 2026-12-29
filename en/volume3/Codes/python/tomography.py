import numpy as np
import scipy.sparse as sp


def tomography(n, angles, m):
    """Tomography matrix for an n x n image, with m
    parallel rays at each angle. Entry (i, j) is the
    approximate length of ray i inside pixel j.
    """
    t = np.linspace(-0.75, 0.75, 4 * n) * n
    s = (np.arange(m) + 0.5 - m / 2) * n / m
    step = t[1] - t[0]
    S, T = np.meshgrid(s, t, indexing="ij")
    rows, cols = [], []
    for k, a in enumerate(angles):
        X = S * np.cos(a) - T * np.sin(a) + n / 2
        Y = S * np.sin(a) + T * np.cos(a) + n / 2
        i = np.floor(Y).astype(int)
        j = np.floor(X).astype(int)
        ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
        ray = np.nonzero(ok)[0] + k * m
        rows.append(ray)
        cols.append(i[ok] * n + j[ok])
    L = np.concatenate(rows)
    C = np.concatenate(cols)
    data = (np.full(len(L), step), (L, C))
    order = (m * len(angles), n * n)
    return sp.csr_matrix(data, shape=order)
