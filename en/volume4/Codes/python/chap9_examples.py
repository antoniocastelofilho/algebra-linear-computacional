"""Redoes the measurements of the second half of Chapter 9.
Usage: python3 chap9_examples.py poisson pca pagerank"""
import sys
import time
import numpy as np
import scipy.fft
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from random_svd import random_svd

nm = np.linalg.norm; g = np.random.default_rng(0)


def timed(f, *a, **k):
    t = time.perf_counter(); x = f(*a, **k); return time.perf_counter() - t, x


def poisson():
    from cube_mesh import cube_mesh
    from cg_amg import cg_amg
    from sparse_factor import sparse_factor
    for n in (500, 1000, 2000):
        A = cube_mesh((n, n)); b = g.random(n*n); lam = 4*np.sin(np.pi*np.arange(1, n + 1)/(2*n + 2))**2
        def sines(): return scipy.fft.idstn(scipy.fft.dstn(b.reshape(n, n), 1)/(lam[:, None] + lam), 1).ravel()
        r = lambda x: f"{nm(b - A @ x)/nm(b):.0e}"
        sines(); t, x = min((timed(sines) for _ in range(3)), key=lambda p: p[0]); print(f"n={n} sines {t:.3f} {r(x)}", flush=True)
        t, x = timed(lambda: sparse_factor(A)(b)); print(f"   cholmod {t:.2f} {r(x)}", flush=True)
        t, x = timed(cg_amg, A, b); print(f"   cg_amg {t:.2f} {r(x[0])} steps {x[1]}", flush=True)


def pca():
    m, n, k = 50000, 1000, 10; s = 1000*0.6**np.arange(k)
    X = np.linalg.qr(g.standard_normal((m, k)))[0]*s @ np.linalg.qr(g.standard_normal((n, k)))[0].T + 0.01*g.standard_normal((m, n))
    t, (U, S, V) = timed(sl.svd, X, full_matrices=False); print(f"gesdd {t:.2f}; sigma {S[[0, 9, 10, -1]].round(3)}", flush=True)
    t, w = timed(lambda: sl.eigh(X.T @ X)); w = np.sqrt(w[0][::-1]); print(f"X^T X, eigh {t:.2f} rel. error of the 10 {abs(w[:k]/S[:k] - 1).max():.0e}", flush=True)
    t, w = timed(ssl.svds, X, k); print(f"svds {t:.2f} error {abs(np.sort(w[1])[::-1]/S[:k] - 1).max():.0e}", flush=True)
    for q in (0, 1, 2): t, w = min((timed(random_svd, X, k, q=q) for _ in range(3)), key=lambda p: p[0]); print(f"random q={q} {t:.2f} error {abs(w[1]/S[:k] - 1).max():.0e}", flush=True)


def pagerank(groups=1):
    n, nz = 1_000_000, 10_000_000
    i = np.minimum((n*g.random(nz)**3).astype("i4"), n - 1); j = g.integers(0, n, nz).astype("i4")      # popular pages: small indices
    if groups > 1: inside = g.random(nz) < 0.999; m = n//groups; i = np.where(inside, j//m*m + i % m, i)      # one link in a thousand leaves the group
    L = sp.csr_array((np.ones(nz), (i, j)), (n, n)); c = L.sum(0); P = (L @ sp.diags_array(1/np.maximum(c, 1))).tocsr(); dangling = c == 0; print("without links:", dangling.sum())
    for a in (0.85, 0.99):
        def step(x): y = a*(P @ x); return y + (1 - y.sum())/n
        def power():
            x = np.full(n, 1/n)
            for k in range(1, 5000):
                y = step(x)
                if abs(y - x).sum() < 1e-10: return y, k
                x = y
        t, (x, k) = timed(power); print(f"alpha={a} power method {t:.2f} s, {k} steps, diff {abs(step(x) - x).sum():.0e}", flush=True)
        c = [0]
        def prod(v): c[0] += 1; return a*(P @ v) + (v.sum() - a*(v.sum() - v[dangling].sum()))/n
        t, (w, V) = timed(ssl.eigs, ssl.LinearOperator((n, n), prod, dtype=float), 1, which="LM", v0=np.full(n, 1/n), tol=1e-10)
        v = V[:, 0].real; v /= v.sum(); print(f"   ARPACK {t:.2f} s, {c[0]} products, diff {abs(step(v) - v).sum():.0e}, eigenvalue {w[0].real}, between the two {abs(v - x).sum():.0e}", flush=True)


def pagerank_groups(): pagerank(100)


def cholesky():
    from koyna_problem import problem
    from sksparse import cholmod
    for n in (14, 20, 28):
        A, b, *_ = problem(n); S = ((A + A.T)/2).tocsc()
        print(f"n={n} largest |A - A^T| / largest |A|: {abs(A - A.T).max()/abs(A).max():.0e}")
        t, F = timed(cholmod.cho_factor, S, order="metis"); tr, x = timed(F.solve, b); print(f"   {t:.2f} + {tr:.2f} s, nnz(L) {F.nnz}, {nm(b - S @ x)/nm(b):.0e}", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]: globals()[name]()
