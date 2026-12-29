import numpy as np


def sor(p, c, v, b, x, omega):
    """One SOR sweep, with A in the CSR format p, c, v.
    With omega = 1, Gauss-Seidel. Returns the new x.
    """
    x = np.array(x, dtype=float)
    for i in range(len(b)):
        s = b[i]
        for k in range(p[i], p[i+1]):
            s -= v[k] * x[c[k]]
            if c[k] == i:
                d = v[k]                 # d = a_{i,i}
        x[i] += omega * s / d            # s = r_i
    return x
