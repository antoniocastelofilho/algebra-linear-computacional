import heapq
import numpy as np
import scipy.sparse as sp


def coarse_points(S):
    """Chooses the coarse points from the strong
    connections. Returns a vector: 1 for coarse, 0 for
    fine.
    """
    T = sp.csr_matrix(S.T)
    uses = np.split(S.indices, S.indptr[1:-1])
    used_by = np.split(T.indices, T.indptr[1:-1])
    weight = np.diff(T.indptr)       # how many use j
    queue = [(-p, i) for i, p in enumerate(weight)]
    heapq.heapify(queue)
    kind = np.full(S.shape[0], -1)       # -1: undecided
    while queue:
        p, i = heapq.heappop(queue)
        if kind[i] >= 0 or -p != weight[i]:
            continue                     # outdated item
        kind[i] = 1
        for j in used_by[i]:
            if kind[j] < 0:
                kind[j] = 0
                for k in uses[j]:
                    if kind[k] < 0:
                        weight[k] += 1
                        item = (-weight[k], k)
                        heapq.heappush(queue, item)
    return kind
