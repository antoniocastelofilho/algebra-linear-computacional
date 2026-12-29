"""Reproduces the numbers of Chapters 3 and 4 of volume 4.
Usage: python3 chap3_4_examples.py [3a 3b 3c 3d 3e 3f 4a 4b 4c 4d]"""
import sys
import warnings
import numpy as np
import scipy.linalg as sl
from best_time import best_time
from lapack_system import lapack_system
g = np.random.default_rng(0); nm = np.linalg.norm


def p3a():
    print("3a lapack_system: kappa1, ferr, berr, error")
    for name, A in (("random 500", g.standard_normal((500, 500))), ("Hilbert 8", sl.hilbert(8)), ("Hilbert 11", sl.hilbert(11))):
        x = np.ones(len(A)); z, k, fe, be = lapack_system(A, A @ x); print("  ", name, f"{k:.1e} {fe:.1e} {be:.1e} error {abs(z-x).max()/abs(z).max():.1e}")


def p3b():
    print("3b symmetric eigenvalues: ev, evd, evr, evx: time, residual, orthogonality")
    for name, n in (("random", 1000), ("random", 2000), ("wilkinson", 1001)):
        A = g.standard_normal((n, n)); A = A + A.T
        if name == "wilkinson": A = np.diag(abs(np.arange(n) - n//2)*1.) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)
        for d in ("ev", "evd", "evr", "evx"):
            t = best_time(lambda: sl.eigh(A, driver=d), repeat=1 if n > 1500 else 2); w, V = sl.eigh(A, driver=d); print("  ", name, n, d, round(t, 3), f"{nm(A@V-V*w)/nm(A):.0e} {nm(V.T@V-np.eye(n)):.0e}", flush=True)
        for q in (10,): print("   only the", q, "largest: evr", round(best_time(lambda: sl.eigh(A, subset_by_index=[n-q, n-1], driver="evr"), repeat=2), 3), "evx", round(best_time(lambda: sl.eigh(A, subset_by_index=[n-q, n-1], driver="evx"), repeat=2), 3), "values only", round(best_time(lambda: sl.eigvalsh(A), repeat=2), 3))


def p3c():
    print("3c SVD: gesdd, gesvd"); from scipy.linalg import lapack; print("   gesvj available:", hasattr(lapack, "dgesvj"))
    for m, n in ((1000, 1000), (4000, 500)):
        A = g.standard_normal((m, n)); print("  ", m, n, [(d, round(best_time(lambda: sl.svd(A, full_matrices=False, lapack_driver=d), repeat=2), 3)) for d in ("gesdd", "gesvd")], "values only", round(best_time(sl.svdvals, A, repeat=2), 3), "full", round(best_time(lambda: sl.svd(A), repeat=1), 3), flush=True)


def p3d():
    print("3d least squares 5000x500: gelsd, gelsy, gelss, gels, normal equations"); from scipy.linalg import lapack
    A = g.standard_normal((5000, 500)); b = g.standard_normal(5000)
    print("  ", [(d, round(best_time(lambda: sl.lstsq(A, b, lapack_driver=d), repeat=2), 3)) for d in ("gelsd", "gelsy", "gelss")], "gels", round(best_time(lambda: lapack.dgels(A, b, lwork=500*64), repeat=2), 3), "normal eq.", round(best_time(lambda: sl.cho_solve(sl.cho_factor(A.T @ A), A.T @ b), repeat=2), 3))
    A[:, 7] = A[:, 3] + A[:, 5]; x = sl.lstsq(A, b)[0]; print("   rank deficient: rank gelsd", sl.lstsq(A, b)[2], "gelsy", sl.lstsq(A, b, lapack_driver="gelsy")[2], "||x|| gelsd", nm(x), "gels", nm(lapack.dgels(A, b, lwork=500*64)[1][:500]), "rank with cond=1e-12:", sl.lstsq(A, b, cond=1e-12)[2], "norm", nm(sl.lstsq(A, b, cond=1e-12)[0]), "numpy:", np.linalg.lstsq(A, b)[2], "residuals", nm(b-A@x), nm(b-A@lapack.dgels(A, b, lwork=500*64)[1][:500]))


def p3e():
    n = 4000; A = g.standard_normal((n, n)); S = A + A.T; C = A @ A.T; b = g.standard_normal(n); from scipy.linalg import lapack
    lw = int(lapack.dsysv_lwork(n)[0]); print("3e n=4000: gesv", round(best_time(lapack.dgesv, A, b, repeat=2), 3), "sysv", round(best_time(lambda: lapack.dsysv(S, b, lwork=lw), repeat=2), 3), "sysv without lwork", round(best_time(lambda: lapack.dsysv(S, b, lwork=1), repeat=1), 3), "posv", round(best_time(lapack.dposv, C, b, repeat=2), 3))
    print("   info: posv on an indefinite matrix ->", lapack.dposv(S, b)[2], " singular gesv ->", lapack.dgesv(np.ones((3, 3)), np.ones(3))[3])


def p3f():
    from mixed_precision import mixed_precision as mixed
    print("3f mixed precision: time (double, mixed, only the LU in single); errors by condition number")
    for n in (2000, 4000, 6000):
        A = g.standard_normal((n, n)); b = A.sum(1); print("  ", n, [round(best_time(f, repeat=4), 3) for f in (lambda: sl.lu_solve(sl.lu_factor(A), b), lambda: mixed(A, b), lambda: sl.lu_factor(np.float32(A)))], "corrections", mixed(A, b)[1], flush=True)
    n = 1000; Q, W = (np.linalg.qr(g.standard_normal((n, n)))[0] for _ in range(2))
    for e in (2, 4, 6, 7, 8):
        A = Q*np.logspace(0, -e, n) @ W.T; b = A.sum(1); x, k = mixed(A, b); E = lambda x: f"{abs(x - 1).max():.0e}"
        print("   kappa 1e", e, "single", E(sl.lu_solve(sl.lu_factor(np.float32(A)), np.float32(b))), "mixed", E(x), "double", E(np.linalg.solve(A, b)), "corrections", k)


def p4a():
    print("4a np.linalg.solve x scipy.linalg.solve (detects), n=3000"); n = 3000; b = g.standard_normal(n); R = g.standard_normal((n, n))
    D = np.diag(1 + g.random(n)); T = np.diag(4*np.ones(n)) + np.diag(np.ones(n-1), 1) + np.diag(np.ones(n-1), -1)
    for name, A in (("diagonal", D), ("tridiagonal", T), ("triangular", np.triu(R) + 100*np.eye(n)), ("pos. definite", R @ R.T + np.eye(n)), ("symmetric", R + R.T), ("general", R)):
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); print("  ", name, "np", round(best_time(np.linalg.solve, A, b, repeat=2), 4), "sl", round(best_time(sl.solve, A, b, repeat=2), 4), flush=True)


def p4b():
    print("4b pitfalls"); S = np.diag(np.ones(6)) + 1e-9*np.ones((6, 6)); w, V = np.linalg.eig(S); print("   eig on a symmetric matrix: ||V^T V - I|| =", nm(V.T @ V - np.eye(6)), "eigh:", nm((lambda V: V.T @ V - np.eye(6))(np.linalg.eigh(S)[1])))
    b = np.ones((3, 1)); x = np.ones(3); print("   (3,1) - (3,) has shape", (b - x).shape); A = np.array([[2, 1], [1, 3]]); A[0, 0] = 2.7; print("   integer stores", A[0, 0])
    B = np.eye(3); v = B[0]; v[0] = 5; print("   view changes the matrix:", B[0, 0]); x = np.linalg.solve(sl.hilbert(8).astype(np.float32), (sl.hilbert(8) @ np.ones(8)).astype(np.float32)); print("   float32 Hilbert 8: error", abs(x-1).max(), x.dtype)
    print("   numerical rank of Hilbert 20:", np.linalg.matrix_rank(sl.hilbert(20))); A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9.]])/10; print("   det of a singular matrix:", np.linalg.det(A), "solve without error:", np.linalg.solve(A, np.ones(3)), "cond", np.linalg.cond(A))
    with warnings.catch_warnings(record=True) as W: warnings.simplefilter("always"); sl.solve(A, np.ones(3)); print("   scipy warns:", [str(w.message) for w in W])
    M = g.standard_normal((3, 2, 2)); print("   solve with a stack: shape", np.linalg.solve(M, np.ones((3, 2, 1))).shape)
    y = g.standard_normal(10**7); f = lambda: np.sum(y*y); print("   sum(y*y)", best_time(f), "y@y", best_time(lambda: y @ y))


def loops(U, b):
    n = len(b); x = b.copy()
    for i in range(n-1, -1, -1):
        for j in range(i+1, n): x[i] -= U[i, j]*x[j]
        x[i] /= U[i, i]
    return x


def inner(U, b):
    n = len(b); x = b.copy()
    for i in range(n-1, -1, -1): x[i] = (x[i] - U[i, i+1:] @ x[i+1:])/U[i, i]
    return x


def p4c():
    from compiled_subst import compiled_subst; n = 2000; U = np.triu(g.standard_normal((n, n))) + 60*np.eye(n); b = g.standard_normal(n); compiled_subst(U, b)
    print("4c substitution n=2000:", [(k, f"{best_time(f, U, b, repeat=v):.1e}") for k, f, v in (("loops", loops, 1), ("inner products", inner, 5), ("numba", compiled_subst, 10), ("trtrs", lambda U, b: sl.solve_triangular(U, b, check_finite=False), 10), ("solve", np.linalg.solve, 2))])


def p4d():
    A = g.standard_normal((4000, 4000)); S = A[:1500, :1500]; S = S + S.T; b = A[0]
    print("4d python: solve4000", round(best_time(np.linalg.solve, A, b, repeat=3), 3), "eigh1500", round(best_time(np.linalg.eigh, S, repeat=3), 3), "svd1000", round(best_time(np.linalg.svd, A[:1000, :1000], repeat=3), 3), "AB", round(best_time(lambda: A @ A, repeat=3), 3))


if __name__ == "__main__":
    for name in sys.argv[1:] or ("3a", "3b", "3c", "3d", "3e", "4a", "4b", "4c", "4d"): globals()["p" + name]()
