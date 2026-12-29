import numpy as np


def spectral_response(om, X, m, r, Sa):
    """Maximum displacements of each mode, one per column,
    when the base moves in direction r. X^T M X = I, with
    M = diag(m), and Sa(w) is the response spectrum. Also
    returns the participation factors gam."""
    gam = X.T @ (m * r)
    q = gam * Sa(om) / om**2
    return X * q, gam            # q_j x_j in column j
