def sim_addition(A, S, beta, i, k):
    """Similarity L A L^{-1}, with L = I + beta E_{i,k},
    and S <- S L^{-1}. Changes A and S in place."""
    A[i, :] += beta * A[k, :]    # rows: L A
    A[:, k] -= beta * A[:, i]    # columns: (L A) L^{-1}
    S[:, k] -= beta * S[:, i]
