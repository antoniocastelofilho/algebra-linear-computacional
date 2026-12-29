"""Reproduz os números dos capítulos 3 e 4 do volume 4.
Uso: python3 cap3_4_exemplos.py [3a 3b 3c 3d 3e 3f 4a 4b 4c 4d]"""
import sys
import warnings
import numpy as np
import scipy.linalg as sl
from mede import mede
from sistema_lapack import sistema_lapack
g = np.random.default_rng(0); nm = np.linalg.norm


def p3a():
    print("3a sistema_lapack: kappa1, ferr, berr, erro")
    for nome, A in (("aleatória 500", g.standard_normal((500, 500))), ("Hilbert 8", sl.hilbert(8)), ("Hilbert 11", sl.hilbert(11))):
        x = np.ones(len(A)); z, k, fe, be = sistema_lapack(A, A @ x); print("  ", nome, f"{k:.1e} {fe:.1e} {be:.1e} erro {abs(z-x).max()/abs(z).max():.1e}")


def p3b():
    print("3b autovalores simétricos: ev, evd, evr, evx: tempo, resíduo, ortogonalidade")
    for nome, n in (("aleatória", 1000), ("aleatória", 2000), ("wilkinson", 1001)):
        A = g.standard_normal((n, n)); A = A + A.T
        if nome == "wilkinson": A = np.diag(abs(np.arange(n) - n//2)*1.) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)
        for d in ("ev", "evd", "evr", "evx"):
            t = mede(lambda: sl.eigh(A, driver=d), vezes=1 if n > 1500 else 2); w, V = sl.eigh(A, driver=d); print("  ", nome, n, d, round(t, 3), f"{nm(A@V-V*w)/nm(A):.0e} {nm(V.T@V-np.eye(n)):.0e}", flush=True)
        for q in (10,): print("   só", q, "maiores: evr", round(mede(lambda: sl.eigh(A, subset_by_index=[n-q, n-1], driver="evr"), vezes=2), 3), "evx", round(mede(lambda: sl.eigh(A, subset_by_index=[n-q, n-1], driver="evx"), vezes=2), 3), "só valores", round(mede(lambda: sl.eigvalsh(A), vezes=2), 3))


def p3c():
    print("3c SVD: gesdd, gesvd"); from scipy.linalg import lapack; print("   gesvj disponível:", hasattr(lapack, "dgesvj"))
    for m, n in ((1000, 1000), (4000, 500)):
        A = g.standard_normal((m, n)); print("  ", m, n, [(d, round(mede(lambda: sl.svd(A, full_matrices=False, lapack_driver=d), vezes=2), 3)) for d in ("gesdd", "gesvd")], "só valores", round(mede(sl.svdvals, A, vezes=2), 3), "full", round(mede(lambda: sl.svd(A), vezes=1), 3), flush=True)


def p3d():
    print("3d mínimos quadrados 5000x500: gelsd, gelsy, gelss, gels, normais"); from scipy.linalg import lapack
    A = g.standard_normal((5000, 500)); b = g.standard_normal(5000)
    print("  ", [(d, round(mede(lambda: sl.lstsq(A, b, lapack_driver=d), vezes=2), 3)) for d in ("gelsd", "gelsy", "gelss")], "gels", round(mede(lambda: lapack.dgels(A, b, lwork=500*64), vezes=2), 3), "normais", round(mede(lambda: sl.cho_solve(sl.cho_factor(A.T @ A), A.T @ b), vezes=2), 3))
    A[:, 7] = A[:, 3] + A[:, 5]; x = sl.lstsq(A, b)[0]; print("   posto deficiente: posto gelsd", sl.lstsq(A, b)[2], "gelsy", sl.lstsq(A, b, lapack_driver="gelsy")[2], "||x|| gelsd", nm(x), "gels", nm(lapack.dgels(A, b, lwork=500*64)[1][:500]), "posto com cond=1e-12:", sl.lstsq(A, b, cond=1e-12)[2], "norma", nm(sl.lstsq(A, b, cond=1e-12)[0]), "numpy:", np.linalg.lstsq(A, b)[2], "resíduos", nm(b-A@x), nm(b-A@lapack.dgels(A, b, lwork=500*64)[1][:500]))


def p3e():
    n = 4000; A = g.standard_normal((n, n)); S = A + A.T; C = A @ A.T; b = g.standard_normal(n); from scipy.linalg import lapack
    lw = int(lapack.dsysv_lwork(n)[0]); print("3e n=4000: gesv", round(mede(lapack.dgesv, A, b, vezes=2), 3), "sysv", round(mede(lambda: lapack.dsysv(S, b, lwork=lw), vezes=2), 3), "sysv sem lwork", round(mede(lambda: lapack.dsysv(S, b, lwork=1), vezes=1), 3), "posv", round(mede(lapack.dposv, C, b, vezes=2), 3))
    print("   info: posv em matriz indefinida ->", lapack.dposv(S, b)[2], " gesv singular ->", lapack.dgesv(np.ones((3, 3)), np.ones(3))[3])


def p3f():
    from precisao_mista import precisao_mista as mista
    print("3f precisão mista: tempo (dupla, mista, só a LU em simples); erros por condição")
    for n in (2000, 4000, 6000):
        A = g.standard_normal((n, n)); b = A.sum(1); print("  ", n, [round(mede(f, vezes=4), 3) for f in (lambda: sl.lu_solve(sl.lu_factor(A), b), lambda: mista(A, b), lambda: sl.lu_factor(np.float32(A)))], "correções", mista(A, b)[1], flush=True)
    n = 1000; Q, W = (np.linalg.qr(g.standard_normal((n, n)))[0] for _ in range(2))
    for e in (2, 4, 6, 7, 8):
        A = Q*np.logspace(0, -e, n) @ W.T; b = A.sum(1); x, k = mista(A, b); E = lambda x: f"{abs(x - 1).max():.0e}"
        print("   kappa 1e", e, "simples", E(sl.lu_solve(sl.lu_factor(np.float32(A)), np.float32(b))), "mista", E(x), "dupla", E(np.linalg.solve(A, b)), "correções", k)


def p4a():
    print("4a np.linalg.solve x scipy.linalg.solve (detecta), n=3000"); n = 3000; b = g.standard_normal(n); R = g.standard_normal((n, n))
    D = np.diag(1 + g.random(n)); T = np.diag(4*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)
    for nome, A in (("diagonal", D), ("tridiagonal", T), ("triangular", np.triu(R) + 100*np.eye(n)), ("pos. definida", R @ R.T + np.eye(n)), ("simétrica", R + R.T), ("geral", R)):
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); print("  ", nome, "np", round(mede(np.linalg.solve, A, b, vezes=2), 4), "sl", round(mede(sl.solve, A, b, vezes=2), 4), flush=True)


def p4b():
    print("4b armadilhas"); S = np.diag(np.ones(6)) + 1e-9*np.ones((6, 6)); w, V = np.linalg.eig(S); print("   eig em matriz simétrica: ||V^T V - I|| =", nm(V.T @ V - np.eye(6)), "eigh:", nm((lambda V: V.T @ V - np.eye(6))(np.linalg.eigh(S)[1])))
    b = np.ones((3, 1)); x = np.ones(3); print("   (3,1) - (3,) tem forma", (b - x).shape); A = np.array([[2, 1], [1, 3]]); A[0, 0] = 2.7; print("   inteiro guarda", A[0, 0])
    B = np.eye(3); v = B[0]; v[0] = 5; print("   vista altera a matriz:", B[0, 0]); x = np.linalg.solve(sl.hilbert(8).astype(np.float32), (sl.hilbert(8) @ np.ones(8)).astype(np.float32)); print("   float32 Hilbert 8: erro", abs(x-1).max(), x.dtype)
    print("   posto numérico de Hilbert 20:", np.linalg.matrix_rank(sl.hilbert(20))); A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9.]])/10; print("   det de matriz singular:", np.linalg.det(A), "solve sem erro:", np.linalg.solve(A, np.ones(3)), "cond", np.linalg.cond(A))
    with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); sl.solve(A, np.ones(3)); print("   scipy avisa:", [str(w.message) for w in W])
    M = g.standard_normal((3, 2, 2)); print("   solve com pilha: forma", np.linalg.solve(M, np.ones((3, 2, 1))).shape)
    y = g.standard_normal(10**7); f = lambda: np.sum(y*y); print("   sum(y*y)", mede(f), "y@y", mede(lambda: y @ y))


def lacos(U, b):
    n = len(b); x = b.copy()
    for i in range(n-1, -1, -1):
        for j in range(i+1, n): x[i] -= U[i, j]*x[j]
        x[i] /= U[i, i]
    return x


def interno(U, b):
    n = len(b); x = b.copy()
    for i in range(n-1, -1, -1): x[i] = (x[i] - U[i, i+1:] @ x[i+1:])/U[i, i]
    return x


def p4c():
    from subst_compilada import subst_compilada; n = 2000; U = np.triu(g.standard_normal((n, n))) + 60*np.eye(n); b = g.standard_normal(n); subst_compilada(U, b)
    print("4c substituição n=2000:", [(k, f"{mede(f, U, b, vezes=v):.1e}") for k, f, v in (("laços", lacos, 1), ("produtos internos", interno, 5), ("numba", subst_compilada, 10), ("trtrs", lambda U, b: sl.solve_triangular(U, b, check_finite=False), 10), ("solve", np.linalg.solve, 2))])


def p4d():
    A = g.standard_normal((4000, 4000)); S = A[:1500, :1500]; S = S + S.T; b = A[0]
    print("4d python: solve4000", round(mede(np.linalg.solve, A, b, vezes=3), 3), "eigh1500", round(mede(np.linalg.eigh, S, vezes=3), 3), "svd1000", round(mede(np.linalg.svd, A[:1000, :1000], vezes=3), 3), "AB", round(mede(lambda: A @ A, vezes=3), 3))


if __name__ == "__main__":
    for nome in sys.argv[1:] or ("3a", "3b", "3c", "3d", "3e", "4a", "4b", "4c", "4d"): globals()["p" + nome]()
