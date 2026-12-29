"""Tests of the codes of volume 4, Chapters 1 to 6.
Usage: python3 test_vol4.py"""
import numpy as np
import scipy.linalg as sl
from best_time import best_time
from verify import verify
from block_product import block_product
from block_lu import block_lu
from lapack_system import lapack_system
from compiled_subst import compiled_subst

import scipy.sparse as sp
from cube_mesh import cube_mesh
from assemble_edges import assemble_edges
from sparse_factor import sparse_factor
from solve_xp import solve_xp
from cg_amg import cg_amg
from count_eigenvalues import count_eigenvalues

g = np.random.default_rng(4)
nm = np.linalg.norm

t = best_time(np.sum, np.ones(10))
assert t > 0

for n in (1, 5, 60):                       # verify: the bound holds
    A = g.standard_normal((n, n)); x = np.ones(n); b = A @ x
    z = np.linalg.solve(A, b) + 1e-6*g.standard_normal(n)
    eta, k, bound = verify(A, b, z); m = lambda v: nm(v, np.inf)
    k1 = np.linalg.cond(A, np.inf)
    assert k <= 1.001*k1 and k > k1/10
    assert m(z - x)/m(z) <= 10*bound and 0 < eta < 1e-5

A = g.standard_normal((13, 9)); B = g.standard_normal((9, 11))
for b in (1, 4, 20):                       # blocks that do not divide n
    assert nm(block_product(A, B, b) - A @ B) < 1e-13

for n in (1, 7, 50):
    A = g.standard_normal((n, n)); A0 = A.copy()
    for b in (1, 3, 16, n):
        M, p = block_lu(A, b)
        L = np.tril(M, -1) + np.eye(n)
        assert nm(A[p] - L @ np.triu(M)) < 1e-12
        assert abs(L).max() <= 1 and nm(A - A0) == 0
    F, piv = sl.lu_factor(A)               # the same factors as LAPACK
    assert nm(F - M) < 1e-11

A = sl.hilbert(6); b = A @ np.ones(6); A0 = A.copy()
x, k, fe, be = lapack_system(A, b)
assert abs(x - 1).max() <= fe and be < 1e-15 and nm(A - A0) == 0
assert 0.1 < k/np.linalg.cond(A, 1) < 1.01

U = np.triu(g.standard_normal((40, 40))) + 9*np.eye(40)
b = g.standard_normal(40); b0 = b.copy()
assert nm(U @ compiled_subst(U, b) - b) < 1e-13 and nm(b - b0) == 0

n = 12                                     # assembly: sum of the E_ij
i = g.integers(0, n, 30); j = (i + g.integers(1, n, 30)) % n
c = g.random(30); d = g.random(n); B = np.diag(d)
for a, b, v in zip(i, j, c):
    e = np.eye(n)[a] - np.eye(n)[b]; B += v*np.outer(e, e)
assert nm(assemble_edges(n, i, j, c, d).toarray() - B) < 1e-13
assert np.linalg.eigvalsh(B).min() > 0

T = 2*np.eye(5) - np.eye(5, k=1) - np.eye(5, k=-1); I = np.eye(5)
K = np.kron(T, I) + np.kron(I, T)
assert nm(cube_mesh((5, 5)).toarray() - K) < 1e-14
K3 = np.kron(K, I) + np.kron(np.eye(25), T)
assert nm(cube_mesh((5, 5, 5)).toarray() - K3) < 1e-14
C = cube_mesh((6, 7), 1 + 100*g.random((6, 7))).toarray()
assert nm(C - C.T) == 0 and np.linalg.eigvalsh(C).min() > 0

A = cube_mesh((30, 30)); b = g.random(900)
R = A + sp.random_array((900, 900), density=1e-3, rng=g)
for B in (A, A - 0.5*sp.eye_array(900), R):   # Cholesky, failure, LU
    assert nm(B @ sparse_factor(B)(b) - b) < 1e-9
x, k, r = cg_amg(A, b)
assert r < 1e-7 and k < 30 and nm(A @ x - b) < 1e-6
w = np.linalg.eigvalsh(A.toarray())
for s in (0.01, 0.2, 1.23, 4.01, 9.0):
    assert count_eigenvalues(A, s) == (w < s).sum()
z = np.zeros(900)                          # b = 0, no NaN
x, k, r = cg_amg(A, z); assert r == 0 and nm(x) == 0
assert verify(np.eye(3), np.zeros(3), np.zeros(3))[::2] == (0, 0)
x = compiled_subst(np.array([[2, 1], [0, 4]]), np.array([1, 1]))
assert nm(x - [0.375, 0.25]) < 1e-15       # integers
try:
    block_lu(np.zeros((3, 3)), 2); assert False
except ValueError:
    pass

from better_factor import better_factor
from mixed_precision import mixed_precision
from random_svd import random_svd
P = A.copy(); P.data = P.data*(1 + 1e-15*g.random(len(P.data)))
Z = sp.random_array((40, 900), density=.02, rng=g)   # saddle point
Z = Z + sp.eye_array(40, 900)
K = sp.block_array([[A, Z.T], [Z, None]])
for B in (A, P, A - 0.5*sp.eye_array(900), R, K):
    b = g.random(B.shape[0]); assert nm(B @ better_factor(B)(b) - b) < 1e-8
M1 = M0 = g.random((60, 60)); b = M1 @ np.ones(60)
x, k = mixed_precision(M1, b); assert abs(x - 1).max() < 1e-10 and 0 < k < 9
x, k = mixed_precision(M1, 0*b); assert k == 0 and nm(x) == 0
H = sl.hilbert(9); assert mixed_precision(H, H @ np.ones(9))[1] == -1
X = np.linalg.qr(g.random((200, 5)))[0]*[9, 5, 3, 2, 1.] @ np.linalg.qr(g.random((80, 5)))[0].T
U, s, Vt = random_svd(X, 3)
assert nm(s - [9, 5, 3]) < 1e-12 and nm(X @ Vt.T - U*s) < 1e-12
x = solve_xp(M0 := g.random((60, 60)), M0 @ np.ones(60))
assert abs(x - 1).max() < 1e-10
print("test_vol4: ok")
