import numpy as np

from resolve_ldlt import resolve_ldlt


def rede_eletrica(de, para, r, u, f):
    """Correntes z e potenciais v de uma rede. O ramo j
    vai do nó de[j] ao nó para[j], com resistência r[j] e
    fonte u[j]; f tem as correntes injetadas nos nós
    1, ..., n. O nó 0 é a terra."""
    m, n = len(de), len(f)
    B = np.zeros((m, n + 1))             # coluna i: nó i
    for j in range(m):
        B[j, de[j]] = 1
        B[j, para[j]] = -1
    B = B[:, 1:]                         # retira a terra
    K = np.block([[np.diag(r), B],
                  [B.T, np.zeros((n, n))]])
    x = resolve_ldlt(K, np.concatenate([u, f]))
    return x[:m], -x[m:]
