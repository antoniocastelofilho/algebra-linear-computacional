"""Reproduz os números dos exemplos do capítulo 1 do volume 3."""
import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from metodos_iterativos import poisson3d


def poisson2d(n):
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    I = sp.identity(n)
    return sp.csr_matrix(sp.kron(I, T) + sp.kron(T, I))


def cholesky_custo(A):
    """Entradas e flops do fator, com ordenação de grau mínimo."""
    F = splu(sp.csc_matrix(A), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
             options=dict(SymmetricMode=True))
    c = np.diff(F.L.indptr).astype(float)
    return int(c.sum()), (c**2).sum()


def gauss_seidel(A, b, tol, kmax=10**5):
    """Varreduras na ordem 1..n: x = x + (D+L)^{-1} r."""
    F = splu(sp.csc_matrix(sp.tril(A)), permc_spec="NATURAL", diag_pivot_thresh=0.0)
    x, r, k = np.zeros_like(b), b.copy(), 0
    while np.linalg.norm(r) > tol*np.linalg.norm(b) and k < kmax:
        x += F.solve(r)
        r = b - A @ x
        k += 1
    return x, k


if __name__ == "__main__":
    print("Preenchimento")
    for n3, n2 in [(10, 32), (20, 89), (30, 164), (40, 253)]:
        for A in (poisson2d(n2), poisson3d(n3)):
            e, f = cholesky_custo(A)
            print(f"  N={A.shape[0]:6d} nnz(A)={A.nnz:7d} nnz(G)={e:9d} flops={f:.2e}", flush=True)
    print("Varreduras, tol=1e-6, b=1")
    for n in (10, 20, 40):
        A = poisson3d(n)
        k = gauss_seidel(A, np.ones(n**3), 1e-6)[1]
        print(f"  n={n} varreduras={k} flops={2*A.nnz*k:.2e}", flush=True)
    print("Exercício: o mesmo no quadrado")
    for n in (32, 64, 128):
        A = poisson2d(n)
        k = gauss_seidel(A, np.ones(n*n), 1e-6)[1]
        print(f"  n={n} varreduras={k} flops={2*A.nnz*k:.2e} Cholesky={cholesky_custo(A)[1]:.2e}", flush=True)
    print("Critério de parada, n=20")
    n = 20; h = 1/(n+1); t = h*np.arange(1, n+1)
    g = t*(1-t)*np.exp(t); d = -(t**2+3*t)*np.exp(t)     # g e g''
    P = lambda a, b, c: np.einsum("i,j,k->ijk", a, b, c).ravel()
    u, f = P(g, g, g), -(P(d, g, g)+P(g, d, g)+P(g, g, d))
    A, b, nh = poisson3d(n), h*h*f, lambda v: h**1.5*np.linalg.norm(v)
    uh = splu(sp.csc_matrix(A)).solve(b)
    print(f"  discretização {nh(u-uh):.2e}, truncamento relativo {nh(A@u-b)/nh(b):.2e}")
    for tol in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8):
        x, k = gauss_seidel(A, b, tol)
        print(f"  tol={tol:.0e} varreduras={k} alg={nh(uh-x):.2e} total={nh(u-x):.2e}")
