import numpy as np


def equilibra(A):
    """Devolve B = diag(d) A e d, com d_i a potência de 2
    mais próxima (em escala logarítmica) do inverso da
    soma da linha i de |A|."""
    soma = np.sum(np.abs(A), axis=1)
    d = 2.0 ** (-np.round(np.log2(soma)))
    return d[:, None] * A, d         # linha i vezes d[i]
