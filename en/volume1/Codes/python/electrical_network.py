import numpy as np

from solve_ldlt import solve_ldlt


def electrical_network(start, end, r, u, f):
    """Currents z and potentials v of a network. Branch j
    goes from node start[j] to node end[j], with
    resistance r[j] and source u[j]; f holds the currents
    injected at nodes 1, ..., n. Node 0 is the ground."""
    m, n = len(start), len(f)
    B = np.zeros((m, n + 1))             # column = node
    for j in range(m):
        B[j, start[j]] = 1
        B[j, end[j]] = -1
    B = B[:, 1:]                         # drops ground
    K = np.block([[np.diag(r), B],
                  [B.T, np.zeros((n, n))]])
    x = solve_ldlt(K, np.concatenate([u, f]))
    return x[:m], -x[m:]
