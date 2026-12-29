def sem_soma(A, S, beta, i, k):
    """Semelhança L A L^{-1}, com L = I + beta E_{i,k}, e
    S <- S L^{-1}. Altera A e S, no lugar."""
    A[i, :] += beta * A[k, :]    # linhas: L A
    A[:, k] -= beta * A[:, i]    # colunas: (L A) L^{-1}
    S[:, k] -= beta * S[:, i]
