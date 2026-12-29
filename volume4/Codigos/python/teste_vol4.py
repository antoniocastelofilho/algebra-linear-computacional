"""Testes dos códigos do volume 4, capítulos 1 a 6.
Uso: python3 teste_vol4.py"""
import numpy as np
import scipy.linalg as sl
from mede import mede
from confere import confere
from produto_blocos import produto_blocos
from lu_blocos import lu_blocos
from sistema_lapack import sistema_lapack
from subst_compilada import subst_compilada

import scipy.sparse as sp
from malha_cubo import malha_cubo
from monta_arestas import monta_arestas
from fatora_esparsa import fatora_esparsa
from resolve_xp import resolve_xp
from cg_amg import cg_amg
from conta_autovalores import conta_autovalores

g = np.random.default_rng(4)
nm = np.linalg.norm

t = mede(np.sum, np.ones(10))
assert t > 0

for n in (1, 5, 60):                       # confere: a cota vale
    A = g.standard_normal((n, n)); x = np.ones(n); b = A @ x
    z = np.linalg.solve(A, b) + 1e-6*g.standard_normal(n)
    eta, k, cota = confere(A, b, z); m = lambda v: nm(v, np.inf)
    k1 = np.linalg.cond(A, np.inf)
    assert k <= 1.001*k1 and k > k1/10
    assert m(z - x)/m(z) <= 10*cota and 0 < eta < 1e-5

A = g.standard_normal((13, 9)); B = g.standard_normal((9, 11))
for b in (1, 4, 20):                       # blocos que não dividem n
    assert nm(produto_blocos(A, B, b) - A @ B) < 1e-13

for n in (1, 7, 50):
    A = g.standard_normal((n, n)); A0 = A.copy()
    for b in (1, 3, 16, n):
        M, p = lu_blocos(A, b)
        L = np.tril(M, -1) + np.eye(n)
        assert nm(A[p] - L @ np.triu(M)) < 1e-12
        assert abs(L).max() <= 1 and nm(A - A0) == 0
    F, piv = sl.lu_factor(A)               # os mesmos fatores do LAPACK
    assert nm(F - M) < 1e-11

A = sl.hilbert(6); b = A @ np.ones(6); A0 = A.copy()
x, k, fe, be = sistema_lapack(A, b)
assert abs(x - 1).max() <= fe and be < 1e-15 and nm(A - A0) == 0
assert 0.1 < k/np.linalg.cond(A, 1) < 1.01

U = np.triu(g.standard_normal((40, 40))) + 9*np.eye(40)
b = g.standard_normal(40); b0 = b.copy()
assert nm(U @ subst_compilada(U, b) - b) < 1e-13 and nm(b - b0) == 0

n = 12                                     # montagem: soma das E_ij
i = g.integers(0, n, 30); j = (i + g.integers(1, n, 30)) % n
c = g.random(30); d = g.random(n); B = np.diag(d)
for a, b, v in zip(i, j, c):
    e = np.eye(n)[a] - np.eye(n)[b]; B += v*np.outer(e, e)
assert nm(monta_arestas(n, i, j, c, d).toarray() - B) < 1e-13
assert np.linalg.eigvalsh(B).min() > 0

T = 2*np.eye(5) - np.eye(5, k=1) - np.eye(5, k=-1); I = np.eye(5)
K = np.kron(T, I) + np.kron(I, T)
assert nm(malha_cubo((5, 5)).toarray() - K) < 1e-14
K3 = np.kron(K, I) + np.kron(np.eye(25), T)
assert nm(malha_cubo((5, 5, 5)).toarray() - K3) < 1e-14
C = malha_cubo((6, 7), 1 + 100*g.random((6, 7))).toarray()
assert nm(C - C.T) == 0 and np.linalg.eigvalsh(C).min() > 0

A = malha_cubo((30, 30)); b = g.random(900)
R = A + sp.random_array((900, 900), density=1e-3, rng=g)
for B in (A, A - 0.5*sp.eye_array(900), R):   # Cholesky, falha, LU
    assert nm(B @ fatora_esparsa(B)(b) - b) < 1e-9
x, k, r = cg_amg(A, b)
assert r < 1e-7 and k < 30 and nm(A @ x - b) < 1e-6
w = np.linalg.eigvalsh(A.toarray())
for s in (0.01, 0.2, 1.23, 4.01, 9.0):
    assert conta_autovalores(A, s) == (w < s).sum()
z = np.zeros(900)                          # b = 0, sem NaN
x, k, r = cg_amg(A, z); assert r == 0 and nm(x) == 0
assert confere(np.eye(3), np.zeros(3), np.zeros(3))[::2] == (0, 0)
x = subst_compilada(np.array([[2, 1], [0, 4]]), np.array([1, 1]))
assert nm(x - [0.375, 0.25]) < 1e-15       # inteiros
try:
    lu_blocos(np.zeros((3, 3)), 2); assert False
except ValueError:
    pass

from fatora_melhor import fatora_melhor
from precisao_mista import precisao_mista
from svd_sorteada import svd_sorteada
P = A.copy(); P.data = P.data*(1 + 1e-15*g.random(len(P.data)))
Z = sp.random_array((40, 900), density=.02, rng=g)   # ponto de sela
Z = Z + sp.eye_array(40, 900)
K = sp.block_array([[A, Z.T], [Z, None]])
for B in (A, P, A - 0.5*sp.eye_array(900), R, K):
    b = g.random(B.shape[0]); assert nm(B @ fatora_melhor(B)(b) - b) < 1e-8
M1 = M0 = g.random((60, 60)); b = M1 @ np.ones(60)
x, k = precisao_mista(M1, b); assert abs(x - 1).max() < 1e-10 and 0 < k < 9
x, k = precisao_mista(M1, 0*b); assert k == 0 and nm(x) == 0
H = sl.hilbert(9); assert precisao_mista(H, H @ np.ones(9))[1] == -1
X = np.linalg.qr(g.random((200, 5)))[0]*[9, 5, 3, 2, 1.] @ np.linalg.qr(g.random((80, 5)))[0].T
U, s, Vt = svd_sorteada(X, 3)
assert nm(s - [9, 5, 3]) < 1e-12 and nm(X @ Vt.T - U*s) < 1e-12
x = resolve_xp(M0 := g.random((60, 60)), M0 @ np.ones(60))
assert abs(x - 1).max() < 1e-10
print("teste_vol4: ok")
