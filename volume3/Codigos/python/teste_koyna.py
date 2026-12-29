"""Testes dos códigos da barragem em 3D (Seção 9.6)."""
import numpy as np
from metodos_iterativos import *
from koyna_volume3 import problema, solucao, YC, NU, PESO
g = np.random.default_rng(0)
# tijolo inclinado: posto 18, movimentos rígidos no núcleo, tensão exata em um campo linear
s = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float); X = s @ (np.eye(3) + .3*g.random((3, 3))) + .05*g.random((8, 3))
K, S = tijolo_elastico(X[None], np.array([2.]), .15); K, S = K[0], S[0]; w = np.linalg.eigvalsh(K)
assert np.allclose(K, K.T) and np.sum(w > 1e-10*w[-1]) == 18 and np.allclose(K @ rigidos(X), 0)
G = g.random((3, 3)); e = (G+G.T)/2; mu = 2/2/1.15; la = 2*.15/(1.15*.7); t = la*np.trace(e)*np.eye(3) + 2*mu*e
assert np.allclose(S @ (X @ G.T).ravel(), t[[0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]])
# cubo unitário: energia de um alongamento simples
K1 = tijolo_elastico(s[None], np.ones(1), 0.)[0][0]; u = np.zeros((8, 3)); u[:, 0] = s[:, 0]; assert np.isclose(u.ravel() @ K1 @ u.ravel(), 1)
# malha e forças: peso, empuxo, positividade
P, T, Y, A, f, l = problema(7); assert np.isclose(-f[1::3].sum()/1e5, 93.05, atol=.01) and np.isclose(f[0::3].sum()/1e5, 9.81*91.75**2/2/1000, rtol=2e-3)
K = monta_tijolos(P, T, Y, NU); V = rigidos(P); assert abs(K @ V).max() < 1e-9*YC and abs(A-A.T).max() < 1e-6
# Proposições: cota de Lambda, PR = V longe dos apoios, matriz grossa anula R
mu = max(np.linalg.eigvalsh(k/np.sqrt(np.outer(np.diag(k), np.diag(k))))[-1] for k in tijolo_elastico(P[T], Y, NU)[0]); assert mu < 5.9
d = A.diagonal(); x = g.random(len(d))
for _ in range(60): x = A @ x/d; x /= np.linalg.norm(x)
assert x @ (A @ x)/(x @ (d*x)) <= mu
Q, R = interp_rigida(A, V[l], 3); AV = A @ V[l]; livre = abs(AV).max(1) < 1e-9*YC; assert livre.mean() > .8 and np.allclose((Q @ R)[livre], V[l][livre])
Ac = Q.T @ A @ Q; om = np.linalg.lstsq((AV/d[:, None]).reshape(-1, 1), (V[l] - Q @ R).reshape(-1), rcond=None)[0][0]
assert np.allclose(Ac @ R, Q.T @ (AV - om*(A @ (AV/d[:, None]))), atol=1e-6*abs(Ac @ R).max())
# o ciclo é simétrico e positivo, e a solução é a do método direto
H = hierarquia_rigida(A, V[l], 3, 400); c = lambda r: ciclo(H, r, 0*r, 1, 1, 1/3); a, b = g.standard_normal((2, len(l)))
assert np.isclose(a @ c(b), b @ c(a)) and a @ c(a) > 0
from scipy.sparse.linalg import spsolve
x, k = gradprec(lambda v: A @ v, c, f[l], 0*a, 1e-10, 200); assert k < 100 and np.allclose(x, spsolve(A.tocsc(), f[l]), rtol=1e-6, atol=1e-9)
print("ok")
