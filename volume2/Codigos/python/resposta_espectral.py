import numpy as np


def resposta_espectral(om, X, m, r, Sa):
    """Deslocamentos máximos de cada modo, um por coluna,
    quando a base se move na direção r. X^T M X = I, com M
    = diag(m), e Sa(w) é o espectro de resposta. Devolve
    também os fatores de participação gam."""
    gam = X.T @ (m * r)
    q = gam * Sa(om) / om**2
    return X * q, gam            # q_j x_j na coluna j
