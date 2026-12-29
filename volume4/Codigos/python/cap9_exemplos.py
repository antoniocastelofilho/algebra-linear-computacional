"""Refaz as medidas da segunda metade do capítulo 9.
Uso: python3 cap9_exemplos.py poisson pca pagerank"""
import sys
import time
import numpy as np
import scipy.fft
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as ssl

nm = np.linalg.norm; g = np.random.default_rng(0)


def cron(f, *a, **k):
    t = time.perf_counter(); x = f(*a, **k); return time.perf_counter() - t, x


def poisson():
    from malha_cubo import malha_cubo
    from cg_amg import cg_amg
    from fatora_esparsa import fatora_esparsa
    for n in (500, 1000, 2000):
        A = malha_cubo((n, n)); b = g.random(n*n); lam = 4*np.sin(np.pi*np.arange(1, n + 1)/(2*n + 2))**2
        def senos(): return scipy.fft.idstn(scipy.fft.dstn(b.reshape(n, n), 1)/(lam[:, None] + lam), 1).ravel()
        r = lambda x: f"{nm(b - A @ x)/nm(b):.0e}"
        senos(); t, x = min((cron(senos) for _ in range(3)), key=lambda p: p[0]); print(f"n={n} senos {t:.3f} {r(x)}", flush=True)
        t, x = cron(lambda: fatora_esparsa(A)(b)); print(f"   cholmod {t:.2f} {r(x)}", flush=True)
        t, x = cron(cg_amg, A, b); print(f"   cg_amg {t:.2f} {r(x[0])} passos {x[1]}", flush=True)


def svd_sorteada(X, k, p=10, q=1):
    Q = np.linalg.qr(X @ g.standard_normal((X.shape[1], k + p)))[0]
    for _ in range(q): Q = np.linalg.qr(X @ np.linalg.qr(X.T @ Q)[0])[0]
    U, s, Vt = sl.svd(Q.T @ X, full_matrices=False); return (Q @ U)[:, :k], s[:k], Vt[:k]


def pca():
    m, n, k = 50000, 1000, 10; s = 1000*0.6**np.arange(k)
    X = np.linalg.qr(g.standard_normal((m, k)))[0]*s @ np.linalg.qr(g.standard_normal((n, k)))[0].T + 0.01*g.standard_normal((m, n))
    t, (U, S, V) = cron(sl.svd, X, full_matrices=False); print(f"gesdd {t:.2f}; sigma {S[[0, 9, 10, -1]].round(3)}", flush=True)
    t, w = cron(lambda: sl.eigh(X.T @ X)); w = np.sqrt(w[0][::-1]); print(f"X^T X, eigh {t:.2f} erro rel. dos 10 {abs(w[:k]/S[:k] - 1).max():.0e}", flush=True)
    t, w = cron(ssl.svds, X, k); print(f"svds {t:.2f} erro {abs(np.sort(w[1])[::-1]/S[:k] - 1).max():.0e}", flush=True)
    for q in (0, 1, 2): t, w = cron(svd_sorteada, X, k, q=q); print(f"sorteada q={q} {t:.2f} erro {abs(w[1]/S[:k] - 1).max():.0e}", flush=True)


def pagerank(grupos=1):
    n, nz = 1_000_000, 10_000_000
    i = np.minimum((n*g.random(nz)**3).astype("i4"), n - 1); j = g.integers(0, n, nz).astype("i4")      # páginas populares: índices pequenos
    if grupos > 1: dentro = g.random(nz) < 0.999; m = n//grupos; i = np.where(dentro, j//m*m + i % m, i)      # um link em mil sai do grupo
    L = sp.csr_array((np.ones(nz), (i, j)), (n, n)); c = L.sum(0); P = (L @ sp.diags_array(1/np.maximum(c, 1))).tocsr(); solta = c == 0; print("sem links:", solta.sum())
    for a in (0.85, 0.99):
        def passo(x): y = a*(P @ x); return y + (1 - y.sum())/n
        def potencia():
            x = np.full(n, 1/n)
            for k in range(1, 5000):
                y = passo(x)
                if abs(y - x).sum() < 1e-10: return y, k
                x = y
        t, (x, k) = cron(potencia); print(f"alfa={a} potências {t:.2f} s, {k} passos, dif {abs(passo(x) - x).sum():.0e}", flush=True)
        c = [0]
        def prod(v): c[0] += 1; return a*(P @ v) + (v.sum() - a*(v.sum() - v[solta].sum()))/n
        t, (w, V) = cron(ssl.eigs, ssl.LinearOperator((n, n), prod, dtype=float), 1, which="LM", v0=np.full(n, 1/n), tol=1e-10)
        v = V[:, 0].real; v /= v.sum(); print(f"   ARPACK {t:.2f} s, {c[0]} produtos, dif {abs(passo(v) - v).sum():.0e}, autovalor {w[0].real}, entre as duas {abs(v - x).sum():.0e}", flush=True)


def pagerank_grupos(): pagerank(100)


def cholesky():
    from problema_koyna import problema
    from sksparse import cholmod
    for n in (14, 20, 28):
        A, b, *_ = problema(n); S = ((A + A.T)/2).tocsc()
        print(f"n={n} maior |A - A^T| / maior |A|: {abs(A - A.T).max()/abs(A).max():.0e}")
        t, F = cron(cholmod.cho_factor, S, order="metis"); tr, x = cron(F.solve, b); print(f"   {t:.2f} + {tr:.2f} s, nnz(L) {F.nnz}, {nm(b - S @ x)/nm(b):.0e}", flush=True)


if __name__ == "__main__":
    for nome in sys.argv[1:]: globals()[nome]()
