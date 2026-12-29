import numpy as np


def dam_loads(P, T, weight, h):
    """Forces at the points of the mesh: self-weight, in
    kN/m^3, and water pressure on the face x = 0, with the
    water level h in meters."""
    f = np.zeros(2 * len(P))
    for t in T:
        V = np.column_stack([np.ones(3), P[t]])
        a = np.linalg.det(V) / 2         # area
        f[2*t + 1] -= weight * a / 3
    m = np.flatnonzero(P[:, 0] == 0)     # upstream face
    y = P[m, 1]
    q = 9.81 * np.maximum(h - y, 0)      # pressure
    for k in range(len(m) - 1):
        d = y[k+1] - y[k]
        f[2*m[k]] += d * (2*q[k] + q[k+1]) / 6
        f[2*m[k+1]] += d * (q[k] + 2*q[k+1]) / 6
    return f
