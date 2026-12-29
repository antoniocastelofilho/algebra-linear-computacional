"""Reproduz os números do capítulo 5 do volume 4.
Uso: python3 cap5_exemplos.py [5a 5b 5c 5d 5e 5f 5g 5h 5i 5j 5k]"""
import sys
import time
import numpy as np
try: from petsc4py import PETSc   # inicia o MPI, se o MUMPS instalado depender dele
except ImportError: pass
import scipy.sparse as sp
import scipy.sparse.linalg as ssl
from mede import mede
from malha_cubo import malha_cubo
g = np.random.default_rng(0); nm = np.linalg.norm


def cron(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k); return time.perf_counter() - t, r


def err(A, x, b):
    m = lambda v: abs(v).max(); return f"{m(b - A @ x)/(ssl.norm(A, np.inf)*m(x) + m(b)):.0e}"


def p5a():
    n = 200; print("5a montagem, n =", n*n)
    t, A = cron(malha_cubo, (n, n)); print("   COO de uma vez", round(t, 4), "nnz", A.nnz)
    C = A.tocoo(); r, c = C.coords
    L = sp.lil_array(A.shape)
    def por_entrada(M, m):
        for a, b, v in zip(r[:m].tolist(), c[:m].tolist(), C.data[:m].tolist()): M[a, b] = v
    t, _ = cron(por_entrada, L, C.nnz); print("   LIL, entrada por entrada", round(t, 3), "+ conversão", round(cron(L.tocsr)[0], 3))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); M = sp.csr_array(A.shape); t, _ = cron(por_entrada, M, 20000); print("   CSR, só as primeiras 20000 entradas", round(t, 2), "todas ~", round(t*(C.nnz/20000)**2, 0))
    t, _ = cron(lambda: A.toarray()[:5, :5]) if n < 120 else (0, 0)


def p5b():
    n = 1000; A = malha_cubo((n, n)); x = g.random(n*n); print("5b produto, n =", n*n, "nnz", A.nnz)
    for f in ("csr", "csc", "coo", "bsr", "dia"): B = A.asformat(f); print("  ", f, round(mede(lambda: B @ x)*1e3, 2), "ms;", "Gflop/s", round(2*A.nnz/mede(lambda: B @ x)/1e9, 2))
    p = g.permutation(n*n); B = A[p][:, p].tocsr(); print("   csr com numeração sorteada", round(mede(lambda: B @ x)*1e3, 2), "ms"); print("   linha de csr", mede(lambda: A[[5]]), "coluna de csr", mede(lambda: A[:, [5]]), "memória MB", (A.data.nbytes + A.indices.nbytes + A.indptr.nbytes)/1e6)


def chol(A, ordem, modo="auto"):
    from sksparse.cholmod import cho_factor
    return cron(cho_factor, A.tocsc(), order=ordem, supernodal_mode=modo)


def p5c():
    print("5c ordenações, CHOLMOD: nnz(L)/1e6, Tflop, tempo total")
    from sksparse.cholmod import symbfact
    for forma in ((300, 300), (30, 30, 30), (50, 50, 50)):
        A = malha_cubo(forma)
        for o in ("natural", "amd", "metis"):
            if o == "natural" and forma[-1] == 50: continue
            t, F = chol(A, o); p = F.get_perm(); c = np.asarray(symbfact(A.tocsc()[p][:, p])[0] if isinstance(symbfact(A.tocsc()[p][:, p]), tuple) else symbfact(A.tocsc()[p][:, p]).count)
            print("  ", forma, o, "nnz(L)", round(c.sum()/1e6, 2), "x nnz(A)", round(c.sum()/A.nnz, 1), "Gflop", round((c.astype(float)**2).sum()/1e9, 2), "tempo", round(t, 3), flush=True)


def p5d():
    print("5d programas: tempo de fatorar, resolver, nnz(L+U)/1e6, erro regressivo")
    import mumps
    from sksparse.umfpack import umf_factor
    for forma in ((500, 500), (40, 40, 40)):
        A = malha_cubo(forma).tocsc(); b = g.random(A.shape[0]); print("  ", forma, "n", A.shape[0], "nnz", A.nnz)
        def mostra(nome, t, res, z): ts, x = cron(res, b); print("     ", nome, "fatorar", round(t, 2), "resolver", round(ts, 3), "nnz", z, "eta", err(A, x, b), flush=True)
        if len(forma) == 2 or forma[0] <= 40: t, F = cron(ssl.splu, A); mostra("splu padrão", t, F.solve, round((F.L.nnz + F.U.nnz)/1e6, 1))
        t, F = cron(ssl.splu, A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); mostra("splu simétrico", t, F.solve, round((F.L.nnz + F.U.nnz)/1e6, 1))
        t, F = cron(umf_factor, A); mostra("umfpack", t, F.solve, "")
        t, F = chol(A, "default"); mostra("cholmod default", t, F.solve, round(F.nnz/1e6, 1))
        t, F = chol(A, "metis"); mostra("cholmod metis", t, F.solve, round(F.nnz/1e6, 1))
        def mum():
            c = mumps.Context(); c.set_matrix(A.tocoo(), symmetric=True); c.factor(); return c
        t, F = cron(mum); mostra("mumps sim.", t, F.solve, F.factor_stats)


def p5e():
    print("5e crescimento, CHOLMOD com metis: n, nnz(L)/1e6, MB, fatorar, resolver")
    for formas in ([(m, m) for m in (125, 250, 500, 1000)], [(m, m, m) for m in (16, 25, 40, 63, 80)]):
        for forma in formas:
            A = malha_cubo(forma).tocsc(); b = g.random(A.shape[0]); t, F = chol(A, "metis"); ts, x = cron(F.solve, b)
            print("  ", forma, A.shape[0], round(F.nnz/1e6, 1), "MB", round(F.nnz*8/1e6), "fatorar", round(t, 2), "resolver", round(ts, 3), "nnz(L)/n", round(F.nnz/A.shape[0]), flush=True); del F


def p5f():
    from sksparse.cholmod import cho_factor
    A = malha_cubo((50, 50, 50)).tocsc(); n = A.shape[0]; print("5f etapas, malha 50^3")
    t, F = chol(A, "metis"); print("   análise + fatoração", round(t, 3)); B = A + 2.*sp.eye_array(n, format="csc")
    t, _ = cron(F.factorize, B); print("   outra matriz com o mesmo padrão", round(t, 3)); b = g.random(n); X = g.random((n, 50))
    print("   um lado direito", round(mede(F.solve, b), 4), "50 de uma vez", round(mede(F.solve, X, vezes=2), 3), "eta", err(B, F.solve(b), b))


def p5g():
    print("5g pivoteamento: a malha 150 x 150 com a diagonal multiplicada por 10^(-t), t sorteado em [0, 14]")
    A = malha_cubo((150, 150)).tolil(); n = A.shape[0]; A.setdiag(4*10.**-g.uniform(0, 14, n)); A = A.tocsc(); x = np.ones(n); b = A @ x
    for lim in (1., .1, .001, 0.):
        t, F = cron(ssl.splu, A, diag_pivot_thresh=lim); z = F.solve(b); r = z + F.solve(b - A @ z); print("   limiar", lim, "tempo", round(t, 2), "nnz", F.L.nnz + F.U.nnz, "eta", err(A, z, b), "erro", f"{abs(z-1).max():.0e}", "eta com um refinamento", err(A, r, b), "erro", f"{abs(r-1).max():.0e}", flush=True)


def p5h():
    from sksparse.spqr import spqr_solve
    import scipy.linalg as sl
    m, n = 60000, 20000; k = 4; lin = np.repeat(np.arange(m), k); ini = g.integers(0, n, m); col = ((ini[:, None] + g.integers(0, 30, (m, k))) % n).ravel()
    A = sp.coo_array((g.standard_normal(m*k), (lin, col)), shape=(m, n)).tocsc(); A = A.tolil(); A[:, 1] = A[:, [0]].tocsr() + 1e-6*A[:, [1]].tocsr(); A = A.tocsc(); b = A @ np.ones(n); print("5h mínimos quadrados esparsos", A.shape, A.nnz)
    def grad(x): r = b - A @ x; return f"{nm(A.T @ r)/(ssl.norm(A)*nm(r)):.0e}"
    t, x = cron(spqr_solve, A, b); x = x[0] if isinstance(x, tuple) else x; print("   SPQR", round(t, 3), grad(x), "erro", nm(x-1)/nm(np.ones(n)))
    t, F = chol((A.T @ A).tocsc(), "amd"); y = F.solve(A.T @ b); print("   normais + CHOLMOD", round(t, 3), grad(y), "erro", nm(y-1)/n**.5, "dif", nm(x-y)/nm(x))
    t, z = cron(ssl.lsmr, A, b, atol=1e-12, btol=1e-12, maxiter=5000); print("   LSMR", round(t, 3), z[2], "passos", grad(z[0]), "dif", nm(x-z[0])/nm(x))


def convec3(m, eps):   # -eps lap u + (1, .5, .25).grad u, contra o vento, vezes h^2
    h = 1/(m+1); I = sp.eye_array(m); D = sp.diags_array([-np.ones(m-1), np.ones(m)], offsets=[-1, 0]); K = lambda a, b, c: sp.kron(sp.kron(a, b), c)
    return sp.csc_array(eps*malha_cubo((m,)*3) + h*(K(D, I, I) + .5*K(I, D, I) + .25*K(I, I, D)))


def stokes(n):   # n x n células, pressão no centro (a primeira é fixada), velocidades nas arestas, vezes h
    from scipy.sparse import eye_array as I, kron, diags_array as dg, block_diag, block_array, hstack
    def T(m, q): d = 2*np.ones(m); d[[0, -1]] = q; return dg([-np.ones(m-1), d, -np.ones(m-1)], offsets=[-1, 0, 1])
    D = dg([np.ones(n-1), -np.ones(n-1)], offsets=[0, -1], shape=(n, n-1))
    A = block_diag([kron(T(n, 3), I(n-1)) + kron(I(n), T(n-1, 2)), kron(T(n-1, 2), I(n)) + kron(I(n-1), T(n, 3))])
    B = -hstack([kron(I(n), D), kron(D, I(n))]).tocsr()[1:]
    return sp.csc_array(block_array([[A, B.T], [B, None]])), sp.csr_array(A)


def mum(A, sim, ordem="auto"):
    import mumps
    F = mumps.Context(); F.set_matrix(A, symmetric=sim); F.factor(ordering=ordem); i = F.mumps_instance.infog
    return F.solve, f"{i[29]/1e6:.1f}" + (f", {i[12]} pivôs negativos" if sim else "")


def compara(A, casos):
    from sksparse.umfpack import umf_factor
    def slu(): F = ssl.splu(A); return F.solve, f"{(F.L.nnz + F.U.nnz)/1e6:.1f}"
    def umf(): F = umf_factor(A); return F.solve, f"{F.nnz/1e6:.1f}"
    b = g.random(A.shape[0]); print("   ordem", A.shape[0], "nnz", A.nnz)
    for nome, f in [("SuperLU", slu), ("UMFPACK", umf)] + casos:
        t, (s, z) = cron(f); ts, x = cron(s, b); print("     ", nome, "fatorar", round(t, 2), "resolver", round(ts, 3), "entradas/1e6", z, "eta", err(A, x, b), flush=True)


def p5i():
    from cap6_exemplos import conv
    print("5i não simétrica: convecção e difusão, eps = 0,01")
    for A in (sp.csc_array(conv(400, 1e-2)), convec3(40, 1e-2)): compara(A, [("MUMPS", lambda: mum(A, False))])


def p5j():
    import pyamg
    n = 250; K, A = stokes(n); print("5j Stokes, pressões:", n*n - 1)
    compara(K, [("MUMPS LU", lambda: mum(K, False)), ("MUMPS LDLT, ordem automática", lambda: mum(K, True)), ("MUMPS LDLT, METIS", lambda: mum(K, True, "metis")), ("MUMPS LDLT, AMD", lambda: mum(K, True, "amd"))])
    b = g.random(K.shape[0]); m = A.shape[0]; c = []
    def f(): P = pyamg.smoothed_aggregation_solver(A).aspreconditioner(); return ssl.minres(K, b, M=ssl.LinearOperator(K.shape, lambda v: np.r_[P @ v[:m], v[m:]]), rtol=1e-8, maxiter=2000, callback=c.append)[0]
    t, x = cron(f); print("      MINRES", round(t, 2), "s,", len(c), "passos, resíduo", f"{nm(b - K @ x)/nm(b):.0e}")


def p5k():
    A = malha_cubo((1000, 1000)).tocsc(); print("5k malha 1000 x 1000, CHOLMOD por ordenação")
    for o in ("default", "amd", "metis"): t, F = chol(A, o); print("     ", o, round(t, 2), "nnz(L)/1e6", round(F.nnz/1e6, 1), flush=True); del F


if __name__ == "__main__":
    for nome in sys.argv[1:]: globals()["p" + nome]()
