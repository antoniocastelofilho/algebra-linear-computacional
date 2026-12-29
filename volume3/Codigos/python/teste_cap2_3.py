"""Testa os códigos e os resultados dos capítulos 2 e 3."""
import numpy as np
from metodos_iterativos import *

g = np.random.default_rng(2)
rho = lambda B: max(abs(np.linalg.eigvals(B)))
n = 4
A = poisson3d(n).toarray()
N = n**3
h = 1/(n+1)
D, L, U = np.diag(np.diag(A)), np.tril(A, -1), np.triu(A, 1)
I = np.eye(N)
b, x = g.standard_normal(N), g.standard_normal(N)
r = b - A @ x
w = 2/(1+np.sin(np.pi*h))
# varredura SOR = x + (D/w+L)^{-1} r
for om in (1, w):
    assert np.allclose(sor(*monta_csr(A), b, x, om), x + np.linalg.solve(D/om+L, r))
BJ, B = I - np.linalg.solve(D, A), lambda om: I - np.linalg.solve(D/om+L, A)
assert np.isclose(rho(BJ), np.cos(np.pi*h))
assert np.isclose(rho(B(1)), np.cos(np.pi*h)**2)
assert abs(rho(B(w)) - (w-1)) < 1e-4          # bloco de Jordan em w-1
assert all(rho(B(om)) > w-1 for om in (.5, 1.3, w-.05, w+.05, 1.9))
m, l = rho(BJ), rho(B(1.2))
assert np.isclose((l+.2)**2, l*1.44*m*m)
assert np.isclose(rho(B(1.9)), .9)
# SSOR: M positivo-definida
om = 1.3
M1 = D/om + L
M = M1 @ np.linalg.inv((2-om)/om*D) @ M1.T
assert np.allclose(I - np.linalg.solve(M, A), (I-np.linalg.solve(M1.T, A)) @ (I-np.linalg.solve(M1, A)))
# identidade da norma de A
C, e = g.standard_normal((N, N)) + 9*I, x
W = np.linalg.solve(C, A @ e)
f = e - W
assert np.isclose(f @ A @ f, e @ A @ e - W @ (C + C.T - A) @ W)
# Kaczmarz = Gauss-Seidel em A A^T y = b, x = A^T y
F = g.standard_normal((6, 6)); c = g.standard_normal(6); y0 = g.standard_normal(6)
K = F @ F.T
y1 = relaxa(K, y0, c - K @ y0, range(6))[0]
assert np.allclose(kaczmarz(F, c, F.T @ y0, range(6)), F.T @ y1)
F, x2 = np.array([[1., 2], [2, 1]]), np.zeros(2)
e2 = []
for k in range(8):
    x2 = kaczmarz(F, np.array([3., 3]), x2, range(2)); e2.append(np.linalg.norm(x2-1))
assert np.isclose(e2[-1]/e2[-2], 16/25)
# Chebyshev: polinômio p_k(B) = T_k(B/rho)/T_k(1/rho)
from numpy.polynomial.chebyshev import Chebyshev
ro = np.cos(np.pi*h); xs = np.linalg.solve(A, b)
lam, Q = np.linalg.eigh(A)
for k in (1, 2, 5):
    xk = chebyshev(lambda z: A @ z, lambda z: z/6, b, ro, 0, k)[0]
    T = Chebyshev.basis(k); p = T((1-lam/6)/ro)/T(1/ro)
    assert np.allclose(xs - xk, Q @ (p*(Q.T @ xs)))
# exemplo 3x3
T3, b3 = np.array([[2., -1, 0], [-1, 2, -1], [0, -1, 2]]), np.array([1., 0, 1])
assert np.allclose(gradconj(lambda z: T3 @ z, b3, 0*b3, 0, 1)[0], [.5, 0, .5])
assert np.allclose(gradconj(lambda z: T3 @ z, b3, 0*b3, 0, 2)[0], 1)
# minimização em Krylov
V = np.linalg.qr(np.column_stack([np.linalg.matrix_power(A, j) @ b for j in range(5)]))[0]
xk = V @ np.linalg.solve(V.T @ A @ V, V.T @ b)
assert np.allclose(gradconj(lambda z: A @ z, b, 0*b, 0, 5)[0], xk)
# tridiagonal de Lanczos a partir de alfa, beta
def cg_coef(A, b, m):
    r = b.copy(); p = r; R, al, be = [], [], []
    for k in range(m):
        q = A @ p; R.append(r/np.linalg.norm(r)); a = r@r/(p@q); r1 = r-a*q
        bt = r1@r1/(r@r); al.append(a); be.append(bt); p = r1+bt*p; r = r1
    return np.array(R).T, al, be
R, al, be = cg_coef(A, b, 6)
t = np.diag([1/al[j] + (be[j-1]/al[j-1] if j else 0) for j in range(6)])
for j in range(5):
    t[j, j+1] = t[j+1, j] = -np.sqrt(be[j])/al[j]
assert np.allclose(R.T @ A @ R, t)
# máxima descida: pior caso, zigue-zague
kap = 9.; A2 = np.diag([1, kap]); e = np.array([kap, 1.])
z = maxdescida(lambda z: A2 @ z, np.zeros(2)+1e-300, -e, 0, 1)[0]
assert np.allclose(-z, (kap-1)/(kap+1)*np.array([kap, -1]))
print("ok")
