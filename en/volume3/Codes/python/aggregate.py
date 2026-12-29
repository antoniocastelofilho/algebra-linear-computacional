import numpy as np


def aggregate(S):
    """Divides the points into aggregates of strong
    neighbors. Returns the number of the aggregate of each
    point.
    """
    n = S.shape[0]
    nbr = np.split(S.indices, S.indptr[1:-1])
    ag = np.full(n, -1)
    m = 0
    for i in range(n):               # free neighborhoods
        if np.all(ag[nbr[i]] < 0) and ag[i] < 0:
            ag[nbr[i]] = ag[i] = m
            m += 1
    before = ag.copy()
    for i in range(n):               # joins the ones left
        if ag[i] < 0:
            near = before[nbr[i]]
            if np.any(near >= 0):
                ag[i] = near[near >= 0][0]
    for i in range(n):                   # new aggregates
        if ag[i] < 0:
            free = nbr[i][ag[nbr[i]] < 0]
            ag[free] = ag[i] = m
            m += 1
    return ag
