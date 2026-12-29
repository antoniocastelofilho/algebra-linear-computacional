"""Reproduz os números dos capítulos 1 e 2 do volume 4.
Uso: python3 cap1_2_exemplos.py [1a 1b 2a 2b 2c 2d 2e 2f]"""
import sys
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from scipy.fft import dstn, idstn
from threadpoolctl import threadpool_limits
from mede import mede
from confere import confere
from produto_blocos import produto_blocos
from lu_blocos import lu_blocos
g = np.random.default_rng(0)


def poisson(m):
    T = sp.diags([-1., 2., -1.], [-1, 0, 1], shape=(m, m)); I = sp.identity(m)
    return sp.csc_matrix(sp.kron(I, T) + sp.kron(T, I))


def senos(b, m):
    l = 2 - 2*np.cos(np.pi*np.arange(1, m+1)/(m+1)); return idstn(dstn(b.reshape(m, m), 1)/(l[:, None] + l), 1).ravel()


def p1a():
    print("1a a mesma matriz (Poisson no quadrado), vista de vários modos; tempos com 4 threads; memória em MB")
    for m in (70, 100):
        S = poisson(m); n = m*m; A = S.toarray(); xe = g.random(n); b = S @ xe; F = np.zeros((m+1, n))
        for d in range(m+1): F[d, :n-d] = np.diagonal(A, -d)
        E = np.zeros((2*m+1, n))
        for d in range(-m, m+1): v = np.diagonal(A, d); E[m-d, max(d, 0):max(d, 0)+len(v)] = v
        L = [("inversa", lambda: np.linalg.inv(A) @ b, 1), ("geral", lambda: np.linalg.solve(A, b), 3), ("positivo-definida", lambda: sl.cho_solve(sl.cho_factor(A, lower=True), b), 3),
             ("banda", lambda: sl.solve_banded((m, m), E, b), 3), ("banda simétrica", lambda: sl.solveh_banded(F, b, lower=True), 3), ("esparsa", lambda: ssl.spsolve(S, b), 5), ("senos", lambda: senos(b, m), 20)]
        for nome, f, v in L: x = f(); print("  ", n, nome, f"{mede(f, vezes=v):.2e}", f"erro {np.linalg.norm(x-xe)/np.linalg.norm(xe):.0e}", flush=True)
        print("   memória: cheia", 8*n*n/1e6, "banda", F.nbytes/1e6, "esparsa", (S.nnz*12)/1e6)


def p1b():
    print("1b confere: eta, kappa, cota, erro")
    for nome, A in (("aleatória", g.standard_normal((500, 500))), ("Hilbert 8", sl.hilbert(8)), ("Hilbert 12", sl.hilbert(12)), ("kappa 1e10", None)):
        if A is None: U, V = [np.linalg.qr(g.standard_normal((200, 200)))[0] for _ in range(2)]; A = U @ np.diag(np.logspace(0, -10, 200)) @ V
        x = np.ones(len(A)); b = A @ x
        for met, z in (("solve", np.linalg.solve(A, b)), ("inversa", np.linalg.inv(A) @ b)):
            print("  ", nome, met, [f"{v:.1e}" for v in confere(A, b, z)], f"erro {abs(z-x).max()/abs(z).max():.1e}")
    A = np.diag([1., 1e-20]) + 0; print("   det", [np.linalg.det(.1*np.eye(k)) for k in (10, 400)])


def p2a():
    print("2a percorrer 8000x8000 por linhas e por colunas (ordem C), 1 thread")
    for n in (500, 2000, 8000):
        A = g.random((n, n)); print("  ", n, "linhas", f"{mede(lambda: [A[i].sum() for i in range(n)]):.2e}", "colunas", f"{mede(lambda: [A[:, j].sum() for j in range(n)]):.2e}", flush=True)


def p2b():
    print("2b Gflop/s dos três níveis, 1 e 4 threads")
    from scipy.linalg import blas
    for th in (1, 4):
        with threadpool_limits(th):
            for n in (100, 500, 1000, 2000, 4000):
                A = np.asfortranarray(g.random((n, n))); B = np.asfortranarray(g.random((n, n))); C = np.zeros((n, n), order="F"); x = g.random(n*n); y = g.random(n*n); u = x[:n].copy(); w = y[:n].copy(); v = max(3, int(2e6/n/n))
                r1 = 2*n*n/mede(blas.daxpy, x, y, vezes=v)/1e9; f = lambda: blas.dgemv(1., A, u, 1., w, overwrite_y=1); r2 = 2*n*n/mede(f, vezes=v)/1e9
                f = lambda: blas.dgemm(1., A, B, 1., C, overwrite_c=1); print("  ", th, n, "axpy(n^2)", round(r1, 1), "gemv", round(r2, 1), "gemm", round(2*n**3/mede(f, vezes=3 if n > 1000 else 10)/1e9, 1), flush=True)


def ijk(A, B):
    n = len(A); C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            s = 0.
            for k in range(n): s += A[i, k]*B[k, j]
            C[i, j] = s
    return C


def ij(A, B):
    n = len(A); C = np.zeros((n, n))
    for i in range(n):
        for j in range(n): C[i, j] = A[i] @ B[:, j]
    return C


def linha(A, B):
    C = np.zeros_like(A)
    for i in range(len(A)): C[i] = A[i] @ B
    return C


def p2c():
    print("2c produto n=300 (1 thread): três laços, produtos internos, linha a linha, blocos de 50, @")
    with threadpool_limits(1):
        A, B = g.random((2, 300, 300))
        for nome, f, v in (("três laços", ijk, 1), ("produtos internos", ij, 3), ("linha a linha", linha, 5), ("blocos 50", lambda A, B: produto_blocos(A, B, 50), 5), ("@", lambda A, B: A @ B, 20)):
            t = mede(f, A, B, vezes=v); print("  ", nome, f"{t:.2e}", round(2*300**3/t/1e9, 3), "Gflop/s", flush=True)
        A, B = g.random((2, 2000, 2000)); print("   n=2000 em blocos:", [(b, round(mede(produto_blocos, A, B, b, vezes=1), 2)) for b in (20, 50, 100, 250, 500, 2000)])


def p2d():
    print("2d LU: blocos b=1.., LAPACK; Gflop/s")
    for n in (1000, 2000):
        A = g.standard_normal((n, n)); fl = 2/3*n**3/1e9
        for th in (1, 4):
            with threadpool_limits(th):
                r = [(b, round(mede(lu_blocos, A, b, vezes=1), 3)) for b in (1, 16, 32, 64, 128, 256, n)]; t = mede(sl.lu_factor, A); print("  ", n, "threads", th, r, "getrf", round(t, 4), round(fl/t, 1), "Gflop/s", flush=True)
    M, p = lu_blocos(A, 64); L = np.tril(M, -1) + np.eye(n); print("   resíduo", np.linalg.norm(A[p] - L @ np.triu(M))/np.linalg.norm(A))


def p2e():
    print("2e threads: tempo com 1,2,3,4")
    A = g.standard_normal((4000, 4000)); S = A @ A.T
    for nome, f in (("gemm 4000", lambda: A @ A), ("getrf 4000", lambda: sl.lu_factor(A)), ("potrf 4000", lambda: sl.cholesky(S)), ("eigh 1500", lambda: np.linalg.eigh(S[:1500, :1500])), ("eig 1000", lambda: np.linalg.eig(A[:1000, :1000])), ("svd 1000", lambda: np.linalg.svd(A[:1000, :1000]))):
        r = []
        for th in (1, 2, 4):
            with threadpool_limits(th): r.append(round(mede(f, vezes=2), 3))
        print("  ", nome, r, "ganho", round(r[0]/r[-1], 2), flush=True)


def p2f():
    print("2f reprodutibilidade: a mesma conta com números de threads diferentes")
    A = g.standard_normal((1500, 1500)); b = g.standard_normal(1500); X = []
    for th in (1, 2, 4):
        with threadpool_limits(th): X.append((A @ A, np.linalg.solve(A, b)))
    print("   A@A", [abs(X[0][0]-Y[0]).max() for Y in X], "solve", [abs(X[0][1]-Y[1]).max() for Y in X]); x = g.standard_normal(10**6)*10**g.uniform(-8, 8, 10**6)
    print("   somas", repr(float(x.sum())), repr(float(x[::-1].copy().sum())), repr(float(sum(x.tolist()))))
    print("   pequenas matrizes: 100 000 produtos 4x4", mede(lambda: [np.eye(4) @ np.eye(4) for _ in range(1)], vezes=1000))


if __name__ == "__main__":
    for nome in sys.argv[1:] or ("1a", "1b", "2a", "2b", "2c", "2d", "2e", "2f"): globals()["p" + nome]()
