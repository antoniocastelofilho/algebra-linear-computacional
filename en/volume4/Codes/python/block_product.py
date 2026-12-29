import numpy as np


def block_product(A, B, b):
    """C = A B, with A, B and C divided into b x b blocks.
    Each term is a product of matrices that fit in the
    cache.
    """
    m, n, p = A.shape[0], B.shape[1], A.shape[1]
    C = np.zeros((m, n))
    for i in range(0, m, b):
        for j in range(0, n, b):
            for k in range(0, p, b):
                Aik = A[i:i+b, k:k+b]
                C[i:i+b, j:j+b] += Aik @ B[k:k+b, j:j+b]
    return C
