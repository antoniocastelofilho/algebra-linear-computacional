import numpy as np
from assemble_edges import assemble_edges


def cube_mesh(shape, coef=None):
    """Matrix of -div(c grad u), without the factor 1/h^2,
    on a grid with shape = (n1, n2) or (n1, n2, n3). The
    array coef has the value of c at each point; on the
    boundary, u = 0.
    """
    coef = np.ones(shape) if coef is None else coef
    num = np.arange(coef.size).reshape(shape)
    I, J, C, d = [], [], [], np.zeros(shape)
    for e in range(len(shape)):
        a, b = np.moveaxis(num, e, 0), np.moveaxis(coef, e, 0)
        I.append(a[:-1].ravel())
        J.append(a[1:].ravel())
        mean = 2 * b[:-1] * b[1:] / (b[:-1] + b[1:])
        C.append(mean.ravel())
        dd = np.moveaxis(d, e, 0)
        dd[0] += b[0]           # neighbor on the boundary
        dd[-1] += b[-1]
    I, J, C = map(np.concatenate, (I, J, C))
    return assemble_edges(coef.size, I, J, C, d.ravel())
