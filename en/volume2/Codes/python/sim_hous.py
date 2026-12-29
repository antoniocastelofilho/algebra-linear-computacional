import numpy as np


def sim_hous(A, Q, v, i, c, l):
    """Similarity H_v A H_v, with H_v acting on the
    indices i. Changes, in place, the rows i of A, from
    column c on, and the columns i, in the first l rows.
    Accumulates Q <- Q H_v."""
    if np.any(v):
        b = 2 / (v @ v)
        A[i, c:] -= b*np.outer(v, v @ A[i, c:])
        A[:l, i] -= b*np.outer(A[:l, i] @ v, v)
        Q[:, i] -= b*np.outer(Q[:, i] @ v, v)
