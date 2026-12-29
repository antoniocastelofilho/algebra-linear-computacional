import numpy as np


def gershgorin(A):
    """Centers and radii of the Gershgorin disks, by
    rows."""
    c = np.diag(A)
    r = abs(A).sum(axis=1) - abs(c)
    return c, r
