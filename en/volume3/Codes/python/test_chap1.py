"""Tests the codes of Chapter 1."""
import numpy as np
from iterative_methods import *

g = np.random.default_rng(1)
A = poisson3d(5)
M = A.toarray()
x = g.standard_normal(125)
assert np.allclose(csr_product(*build_csr(M), x), A @ x)
assert np.allclose(poisson3d_product(x, 5), A @ x)
b = g.standard_normal(125)
W = g.standard_normal((125, 4))
y, r = correct(M, x, b - M @ x, W, W)
assert np.allclose(r, b - M @ y) and np.allclose(W.T @ r, 0)
L = np.tril(M)
y, r = relax(L, x, b - L @ x, range(125))
assert np.allclose(L @ y, b)
y, r = relax(M, x, b - M @ x, range(125))
assert np.allclose(y, x + np.linalg.solve(L, b - M @ x))
y, r, k = relax_largest(M, 0*b, b, 1e-6, 10**6)
assert np.allclose(M @ y, b, atol=1e-4)
# example of the three coordinates, done by hand in the text
T = np.array([[2., -1, 0], [-1, 2, -1], [0, -1, 2]])
y, r = relax(T, np.zeros(3), np.array([1., 0, 1]), range(3))
assert np.allclose(y, [1/2, 1/4, 5/8])
print("ok")
