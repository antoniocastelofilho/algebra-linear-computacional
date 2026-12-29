"""Recomputes the numbers, tables, and figures calculated in
Chapters 4 and 5 with the codes of the book.

Usage, in this folder:
    python reproduce_tables.py               all sections
    python reproduce_tables.py hilbert pca   only the chosen ones

The sections 'image', 'restoration', 'fill_in', and 'koyna'
rewrite images in the folder Figures. Requires NumPy, SciPy, and
Matplotlib. The last digits of the rounding errors depend on the
computer and on the versions of the libraries.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from numpy.linalg import cond, inv, norm
import scipy.sparse.linalg
from scipy import sparse
from scipy.linalg import hilbert, invhilbert, toeplitz
from scipy.sparse.csgraph import reverse_cuthill_mckee

from special_matrices import *

FIGURES = Path(__file__).resolve().parents[2] / 'Figures'


def wilkinson(n):
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1
    return W


def distances(n):
    i = np.arange(n)
    return np.abs(i[:, None] - i[None, :]).astype(float)


def poisson(n):
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    return np.kron(np.eye(n), T) + np.kron(T, np.eye(n))


def error(xc, x):
    return norm(xc - x) / norm(x)


def residual(A, xc, b):
    return norm(b - A @ xc) / (norm(A, 2) * norm(xc))


def solve_chol(G, b):
    return back_subst(G.T, forward_subst(G, b))


# ------------------------------------------------- Chapter 4
def wilkinson_hilbert():
    """Growth in W_60, conditioning of H_n, refinement."""
    W, x = wilkinson(60), np.ones(60)
    b = W @ x
    print(f'W_60: kappa_2 = {cond(W):.1f}')
    for steps in (0, 1, 2):
        print(f'  {steps} step(s): {error(refinement(W, b, steps), x):.2g}')
    for n in (4, 8, 12):
        H, x = hilbert(n), np.ones(n)
        b = H @ x
        xc = solve_plu(H, b)
        print(f'H_{n}: kappa_2 = {cond(H):.1e}, error = {error(xc, x):.1e}, '
              f'residual = {residual(H, xc, b):.1e}, '
              f'refined = {error(refinement(H, b, 1), x):.1e}')


def conditioning():
    """Scaling and estimation of kappa_1."""
    M = 1e20
    A, b = np.array([[1, M], [1, 1]]), np.array([M, 2.0])
    B, d = equilibrate(A)
    print('without scaling:', solve_plu(A, b),
          ' with:', solve_plu(B, d * b),
          f' kappa_inf(B) = {cond(B, np.inf):.2f}')
    n = 60
    T = np.eye(n) - np.triu(np.ones((n, n)), 1)
    Ti = np.eye(n) + sum(2.0**(k - 1) * np.eye(n, k=k)
                         for k in range(1, n))
    V = np.linspace(0, 1, 12)[:, None] ** np.arange(12)
    W, F = wilkinson(60), distances(100)
    for name, A, Ai in (('T_60', T, Ti), ('W_60', W, inv(W)),
                        ('H_4', hilbert(4), invhilbert(4)),
                        ('H_8', hilbert(8), invhilbert(8)),
                        ('H_12', hilbert(12), invhilbert(12)),
                        ('F_100', F, inv(F)),
                        ('Vandermonde', V, inv(V))):
        k, c = norm(A, 1) * norm(Ai, 1), estimate_cond1(A, *lu_pivot(A))
        print(f'{name:12s} kappa_1 = {k:.1e}  estimate = {c:.1e}  '
              f'ratio = {c / k:.2f}')


def indefinite():
    """Symmetric indefinite matrices."""
    A = np.array([[1e-20, 1], [1, 1]])
    print('small pivot:', solve_ldlt(A, np.array([1.0, 2])))
    for n in (10, 100, 400):
        A, x = distances(n), np.ones(n)
        L, D, p = ldlt_bk(A)
        e = np.linalg.eigvalsh(D)
        print(f'F_{n}: inertia ({np.sum(e > 0)}, {np.sum(e < 0)}), '
              f'2x2 blocks: {np.count_nonzero(np.diag(D, -1))}, '
              f'error = {error(solve_ldlt(A, A @ x), x):.1e}')
    x = np.ones(100)
    for delta in (1e-2, 1e-6, 1e-10):
        A = distances(100) + delta * np.eye(100)
        b = A @ x
        F = simple_lu(A)
        y = forward_subst(np.tril(F, -1) + np.eye(100), b)
        x1 = back_subst(np.triu(F), y)
        print(f'delta = {delta:.0e}: no swaps = {error(x1, x):.1e}, '
              f'Bunch-Kaufman = {error(solve_ldlt(A, b), x):.1e}, '
              f'PA = LU = {error(solve_plu(A, b), x):.1e}, '
              f'kappa_2 = {cond(A):.1e}')


def lauchli():
    """Loss of orthogonality."""
    e = 1e-8
    A = np.array([[1, 1, 1], [e, 0, 0], [0, e, 0], [0, 0, e]])
    print(f'kappa_2 = {cond(A):.1e}')
    for name, Q in (('classical GS', gram_schmidt(A, False)[0]),
                    ('modified GS', gram_schmidt(A, True)[0]),
                    ('Householder', qr_householder(A)[0])):
        print(f'{name}: {norm(np.eye(Q.shape[1]) - Q.T @ Q, 2):.1e}')
    print('least squares:', ls_householder(A, np.array([3, e, e, e])))


def sensitivity():
    """Residual and sensitivity; minimum norm; rank deficiency."""
    k = np.arange(9)
    A, x = (20.0 + k)[:, None] ** np.arange(4), np.ones(4)
    w = np.array([1, -8, 28, -56, 70, -56, 28, -8, 1.0])
    G = simple_cholesky(A.T @ A)
    print(f'kappa_2 = {cond(A):.1e}, kappa_2 u = {cond(A) * 2**-53:.1e}')
    for theta in (0, 1e2, 1e3, 1e4):
        b = A @ x + theta * w
        r = theta * norm(w) / (norm(A, 2) * norm(x))
        print(f'theta = {theta:.0e}: ratio = {r:.2g}, '
              f'QR = {error(ls_householder(A, b), x):.1e}, '
              f'normal = {error(solve_chol(G, A.T @ b), x):.1e}')
    print('minimum norm:', minimum_norm(np.array([[3, 0, 4], [5, 3, 0.0]]),
                                        np.array([25, 40.0])))


def updating():
    """Updating of factors."""
    A = np.array([[1.0, 0, 1], [1, 1, 2], [1, 2, 4]])
    G0, x = simple_cholesky(A.T @ A), np.array([1.0, 3, 5])
    G = chol_update(G0, x)
    print('G^T =', G0.T.round(4).tolist())
    print('line with (3,5):', back_subst(G[:2, :2].T, G[2, :2]),
          f' residual^2 = {G[2, 2]**2:.4f},'
          f' back: {norm(chol_downdate(G, x) - G0):.1e}')
    n = 50
    k = np.arange(1, n + 1)
    B = hilbert(n) + np.eye(n)
    Q, R = qr_householder(B)
    for j in range(1, 1001):
        u, v = np.cos(j * k) / n, np.sin(j * k + 1) / n
        Q, R = qr_rank1(Q, R, u, v)
        B += np.outer(u, v)
    print(f'1000 updates: {norm(B - Q @ R, 2) / norm(B, 2):.1e}, '
          f'{norm(np.eye(n) - Q.T @ Q, 2):.1e}')


def constraints_tikhonov():
    """Equality constraints and regularization."""
    A, b = np.array([[1.0, 0], [1, 1], [1, 2]]), np.array([1.0, 2, 4])
    C, d = np.array([[1.0, 1]]), np.array([2.0])
    print('line through (1,2):', constrained_ls(A, b, C, d))
    K = np.block([[A.T @ A, C.T], [C, np.zeros((1, 1))]])
    print('by Lagrange:       ', solve_ldlt(K, np.concatenate([A.T @ b, d])))
    H, x = hilbert(12), np.ones(12)
    b = H @ x + 1e-6 * (-1.0) ** np.arange(1, 13)
    s = np.linalg.svd(H, compute_uv=False)
    for mu in (0, 1e-8, 1e-6, 1e-4, 1e-2, 1):
        xm = tikhonov(H, b, mu) if mu > 0 else solve_plu(H, b)
        k = np.sqrt((s[0]**2 + mu**2) / (s[-1]**2 + mu**2))
        print(f'mu = {mu:.0e}: kappa_2 = {k:.1e}, error = {error(xm, x):.1e}, '
              f'residual = {norm(b - H @ xm):.1e}')


def toeplitz_circulant():
    """Circulant by FFT and Toeplitz by Levinson."""
    c, b = np.array([4.0, -1, 0, -1]), np.array([1.0, 0, 0, 0])
    print('24 x =', 24 * solve_circulant(c, b))
    z = np.cos(np.arange(1, 1025.0)**2)
    print(f'recursive_fft: {error(recursive_fft(z), np.fft.fft(z)):.1e}')
    print('levinson:', *levinson_toeplitz(np.array([2.0, -1, 0]), np.ones(3)))
    x = np.ones(500)
    for s in (1, 2, 3, 3.5):
        t = np.exp(-(np.arange(500) / s)**2)
        T = toeplitz(t)
        b = T @ x
        x1 = levinson_toeplitz(t, b)[0]
        x2 = solve_chol(simple_cholesky(T), b)
        print(f's = {s}: kappa_2 = {cond(T):.1e}, Levinson '
              f'{residual(T, x1, b):.1e} {error(x1, x):.1e}, Cholesky '
              f'{residual(T, x2, b):.1e} {error(x2, x):.1e}')


# ------------------------------------------------- Chapter 5
def fitting():
    """Polynomial fitting, centering, constraint, and updating."""
    t = np.arange(2000.0, 2021)
    A = np.column_stack([np.ones(21), t])
    Ac = np.column_stack([np.ones(21), t - t.mean()])
    print(f'centering: {cond(A):.1e} -> {cond(Ac):.2g}')
    t0 = np.linspace(0, 1, 100)
    for name, t in (('[0,1]', t0), ('[-1,1]', 2 * t0 - 1)):
        for degree in (5, 10, 14):
            A, c = t[:, None] ** np.arange(degree + 1), np.ones(degree + 1)
            y = A @ c
            try:
                G = simple_cholesky(A.T @ A)
                en = f'{error(solve_chol(G, A.T @ y), c):.1e}'
            except ValueError:
                en = 'Cholesky fails'
            print(f'{name} degree {degree}: kappa_2 = {cond(A):.1e}, '
                  f'QR = {error(ls_householder(A, y), c):.1e}, normal = {en}')
    t, y = np.arange(-2.0, 3), np.array([3.0, 1, 0, 1, 4])
    A = t[:, None] ** np.arange(3)
    print('35 c =', 35 * polynomial_fit(t, y, 2))
    R = qr_householder(np.column_stack([A, y]))[1]
    G = chol_update(R[:4].T, np.array([1.0, 3, 9, 8]))
    print('with (3,8): 28 c =', 28 * back_subst(G[:3, :3].T, G[3, :3]),
          f' residual = {abs(G[3, 3]):.4f}')
    print('with p(0) = 0:', constrained_ls(A, y, np.array([[1.0, 0, 0]]),
                                         np.zeros(1)))


def poisson_error():
    """Poisson by banded Cholesky and by the sine transform."""
    f = lambda x, y: 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    for name, solve, grids in (
            ('band', lambda n: poisson2d(f, n)[0], (10, 20, 40, 80)),
            ('sine', lambda n: fast_poisson(f, n), (80, 1023))):
        for n in grids:
            s = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
            e = np.abs(solve(n) - np.outer(s, s)).max()
            print(f'{name}, n = {n}: error = {e:.1e}, '
                  f'error/h^2 = {e * (n + 1)**2:.2f}')
    d = np.abs(poisson2d(f, 80)[0] - fast_poisson(f, 80)).max()
    print(f'difference, n = 80: {d:.1e}')


def fill_in():
    """Nonzero entries of G for n = 20, and figure."""
    n = 20
    A = poisson(n)
    N = n * n
    print(f'tril(A): {np.count_nonzero(np.tril(A))}, '
          f'band: {N * (n + 1) - n * (n + 1) // 2}')
    q, p = np.random.default_rng(1).permutation(N), minimum_degree(A)
    for name, o in (('natural', np.arange(N)), ('random', q),
                    ('minimum degree', p)):
        c = symbolic_elimination(A[np.ix_(o, o)]) + 1
        print(f'{name}: {c.sum()}')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    G1 = np.linalg.cholesky(A)
    G2 = np.linalg.cholesky(A[np.ix_(p, p)])
    for axis, M, name in zip(axes, (A, G1, G2),
                             ('A', 'G, natural order', 'G, minimum degree')):
        M = np.abs(M) > 1e-14
        axis.spy(M, markersize=0.9, color='black')
        axis.set_title(f'{name}: {M.sum()}', fontsize=12)
        axis.tick_params(labelsize=9, top=False, labeltop=False,
                         bottom=True, labelbottom=True)
    fig.tight_layout()
    fig.savefig(FIGURES / 'poisson_spy.png', dpi=200)


def orderings():
    """Entries of G and Cholesky flops for four orderings."""
    for n in (15, 31, 63):
        A = poisson(n)
        r = reverse_cuthill_mckee(sparse.csr_array(A), symmetric_mode=True)
        V = np.arange(n * n).reshape((n, n), order='F')
        for name, p in (('natural', np.arange(n * n)),
                        ('Cuthill-McKee', r),
                        ('minimum degree', minimum_degree(A)),
                        ('dissection', nested_dissection(V))):
            c = symbolic_elimination(A[np.ix_(p, p)]) + 1
            print(f'n = {n}, {name}: {c.sum()} entries, '
                  f'{(c**2).sum() / 1000:.0f} thousand flops', flush=True)


def network():
    """Wheatstone bridge."""
    start, end = [1, 1, 2, 2, 3, 0], [2, 3, 3, 0, 0, 1]
    u, f = np.array([0, 0, 0, 0, 0, 10.0]), np.zeros(3)
    r = np.array([1.0, 2, 1, 2, 1, 1])
    z, v = electrical_network(start, end, r, u, f)
    print('6 z =', 6 * z, ' 6 v =', 6 * v)
    B = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1],
                  [0, 1, 0], [0, 0, 1], [-1, 0, 0.0]])
    K = np.block([[np.diag(r), B], [B.T, np.zeros((3, 3))]])
    e = np.linalg.eigvalsh(ldlt_bk(K)[1])
    print(f'inertia of K: ({np.sum(e > 0)}, {np.sum(e < 0)})')
    G = simple_cholesky(B.T @ np.diag(1 / r) @ B)
    G = chol_downdate(G, np.array([0, 1.0, -1]) / np.sqrt(r[2]))
    print('without branch 3: v =', solve_chol(G, f - B.T @ (u / r)))
    for r3 in (1e-4, 1e-8, 1e-12, 1e-15, 0):
        r[2] = r3
        z, zn = electrical_network(start, end, r, u, f)[0][2], np.nan
        if r3 > 0:
            G = simple_cholesky(B.T @ np.diag(1 / r) @ B)
            w = solve_chol(G, f - B.T @ (u / r))
            zn = (w[1] - w[2]) / r3
        print(f'r3 = {r3:.0e}: z3 (K) = {z:.9f}, z3 (potentials) = {zn:.9f}')


def synthetic_image(n=200):
    X, Y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1))
    A = 0.5 + 0.3 * (np.sin(2 * np.pi * 4 * X / n)
                     * np.sin(2 * np.pi * 3.5 * Y / n))
    A[(X - 100)**2 + (Y - 100)**2 <= 50**2] = 0.9
    A[20:80, 135:175] = 0.1
    return A


def save(X, name):
    """Saves X, with values from 0 to 1, in shades of gray."""
    plt.imsave(FIGURES / name, np.clip(X, 0, 1), cmap='gray',
               vmin=0, vmax=1)


def image():
    """Image compression by the SVD, with the figures."""
    A = synthetic_image()
    m, n = A.shape
    s = np.linalg.svd(A, compute_uv=False)
    for k in (1, 5, 10, 20, 40):
        E = A - rank_approximation(A, k)
        print(f'k = {k}: error_F = {norm(E) / norm(A):.2g}, '
              f'memory = {k * (m + n + 1) / (m * n):.0%}, '
              f'error_2 - sigma = {norm(E, 2) - s[k]:.0e}')
    save(A, 'svd_image_orig.png')
    for k in (5, 20):
        save(rank_approximation(A, k), f'svd_image_{k}.png')


def pca():
    """Principal components."""
    g = np.random.default_rng(1)
    s = g.standard_normal(200)
    X = (np.array([5.0, -1, 2]) + np.outer(s, [2, 1, -1])
         + 0.2 * g.standard_normal((200, 3)))
    U, s, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    print('singular values:', s.round(1),
          f' explained: {s[0]**2 / np.sum(s**2):.1%}',
          ' v1 =', (Vt[0] * np.sign(Vt[0, 0])).round(3))


def restoration():
    """Restoration of an image and of a signal, with the figures."""
    g = np.random.default_rng(1)
    A, n = synthetic_image(), 200
    d = np.minimum(np.arange(n), n - np.arange(n))
    c = np.exp(-d**2 / (2 * 1.5**2))
    c /= c.sum()
    C = toeplitz(c)
    R = 1e-3 * g.standard_normal((n, n))
    B = C @ A @ C.T + R
    print(f'kappa_2 = {cond(C)**2:.1e}, blurred: {error(B, A):.3f}, '
          f'noise: {norm(R):.3f}')
    save(B, 'blurred.png')
    for mu, name in ((0, 'restored_0.png'), (1e-3, ''), (1e-2, ''),
                     (3e-2, 'restored_mu.png'), (1e-1, '')):
        X = restore_image(B, c, mu)
        print(f'mu = {mu:.0e}: error = {error(X, A):.2g}, '
              f'residual = {norm(C @ X @ C.T - B):.3g}')
        if name:
            save(X, name)
    s = np.arange(1, n + 1) / n
    x = ((s > 0.2) & (s < 0.4)).astype(float)
    x += ((s > 0.55) & (s < 0.9)) * np.sin(np.pi * (s - 0.55) / 0.35)**2
    t = np.exp(-np.arange(n)**2 / (2 * 2**2))
    t /= t[0] + 2 * t[1:].sum()
    T = toeplitz(t)
    b = T @ x + 1e-3 * g.standard_normal(n)
    print(f'signal: kappa_2 = {cond(T):.1e}, blurred: {error(b, x):.3f}')
    for mu in (0, 1e-3, 1e-2, 3e-2, 1e-1):
        tm = t.copy()
        tm[0] += mu
        y = levinson_toeplitz(tm, b)[0]
        print(f'  mu = {mu:.0e}: error = {error(y, x):.2g}')


def pagerank_example():
    """PageRank with five pages."""
    L = np.zeros((5, 5))
    for j, i in ((1, 2), (1, 3), (2, 3), (3, 1), (4, 1), (4, 3), (4, 5)):
        L[i-1, j-1] = 1                  # j points to i
    for alpha in (0.85, 0.5):
        print(f'alpha = {alpha}:', pagerank(L, alpha).round(3))
    L[3, 4] = 1
    print('with 5 -> 4:', pagerank(L, 0.85).round(3))


def stresses(P, T, C, u):
    """Stresses (sigma_x, sigma_y, tau), in MPa, in each triangle."""
    return np.array([elastic_triangle(P[t], C)[1]
                     @ np.column_stack([u[2*t], u[2*t+1]]).flatten()
                     for t in T]) / 1000


def tension(s):
    """Largest principal stress."""
    return (s[:, 0] + s[:, 1]) / 2 + np.hypot((s[:, 0] - s[:, 1]) / 2, s[:, 2])


Y, NU, WEIGHT = 31027e3, 0.15, 2643 * 9.81 / 1000
C = Y / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0],
                                [0, 0, (1 - NU) / 2]])


def koyna_orderings():
    """Fill-in and cost of Cholesky for three orderings."""
    for n in (8, 16, 32):
        P, T = dam_mesh(n)
        m = 2 * (n + 1)
        A = assemble_stiffness(P, T, C)[m:, m:].toarray()
        N = len(A)
        g = np.arange(N).reshape((3 * n, n + 1, 2))
        for name, p in (('by rows', np.arange(N)),
                        ('by columns', g.transpose(1, 0, 2).flatten()),
                        ('minimum degree', minimum_degree(A))):
            c = symbolic_elimination(A[np.ix_(p, p)]) + 1
            print(f'n = {n}, {name}: N = {N}, {c.sum()} entries, '
                  f'{(c**2).sum() / 1000:.0f} thousand flops', flush=True)
        print(f'  triangle of A: {np.sum(np.tril(A) != 0)}, '
              f'kappa_2 = {cond(A):.1e}' if n < 32 else '')


def koyna_meshes():
    """Mesh refinement, water levels and reactions."""
    levels = (0, 103 / 2, 91.75, 103)
    for n in (8, 16, 32, 64, 128):
        P, T = dam_mesh(n)
        m = 2 * (n + 1)
        K = assemble_stiffness(P, T, C)
        F = np.column_stack([dam_loads(P, T, WEIGHT, h)
                             for h in levels])
        U = solve_supported(K, F, m)
        R = K @ U - F
        s = stresses(P, T, C, U[:, 2])
        middle = np.any(T == n * (n + 1), axis=1)
        heel = np.any(T == 0, axis=1)
        g = P[T].mean(axis=1)
        a = np.array([np.linalg.det(np.column_stack([np.ones(3), P[t]]))
                      for t in T]) / 2
        z = np.hypot(g[:, 0], g[:, 1]) < 7
        mean = tension(s)[z] @ a[z] / a[z].sum()
        n2 = sparse.linalg.eigsh(K[m:, m:], 1, return_eigenvectors=False)[0]
        e = norm(R[m:, 2]) / (n2 * norm(U[:, 2]))
        print(f'n = {n}: N = {len(U) - m}, crest = '
              f'{1000 * U[-m, 2]:.3f} mm, sigma_y on the face = '
              f'{s[middle, 1].mean():.3f}, tension at the heel = '
              f'{tension(s)[heel].max():.2f}, mean = {mean:.3f}, '
              f'residual = {e:.1e}', flush=True)
        if n == 64:
            x, V = P[:n+1, 0], R[1:m:2]
            for k, h in enumerate(levels):
                print(f'  level {h}: crest = {1000 * U[-m, k]:.2f} mm, '
                      f'reaction = {V[:, k].sum() / 1000:.2f} MN, thrust = '
                      f'{-R[0:m:2, k].sum() / 1000:.2f} MN, '
                      f'x = {x @ V[:, k] / V[:, k].sum():.2f} m')
            v = stresses(P, T, C, U[:, 0])
            i = np.argmax(tension(v))
            print(f'  empty: largest tension {tension(v)[i]:.2f} MPa at '
                  f'{P[T[i]].mean(axis=0).round(1)}')


def base_stress(n):
    """sigma_y in the triangles on the base, reservoir full."""
    P, T = dam_mesh(n)
    F = dam_loads(P, T, WEIGHT, 91.75)[:, None]
    U = solve_supported(assemble_stiffness(P, T, C), F, 2 * (n + 1))
    b = T[:n]                    # triangles with a side on the base
    return P[b, 0].mean(axis=1), stresses(P, b, C, U[:, 0])[:, 1]


def koyna_figures():
    """Cross section, deformed dam and stresses on the base."""
    outline = np.array([[0, 0], [70, 0], [19.25, 66.5], [14.8, 103],
                        [0, 103], [0, 0]]).T
    water = dict(color='#d3e3ee', lw=0)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9,
                         'mathtext.fontset': 'dejavuserif',
                         'pdf.fonttype': 42})
    P, T = dam_mesh(6)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 3.0), layout='constrained')
    ax[0].fill([-32, 0, 0, -32], [0, 0, 91.75, 91.75], **water)
    ax[0].plot(*outline, 'k', lw=1.2)
    ax[0].annotate('', (-3, 0), (-3, 91.75),
                   arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax[0].text(-6, 46, '91.75', rotation=90, va='center', ha='right')
    for x, y, t, h, v in ((7.4, 106, '14.80', 'center', 'bottom'),
                          (35, -4, '70.00', 'center', 'top'),
                          (9.6, 68, '19.25', 'center', 'bottom'),
                          (54, 33, '66.50', 'left', 'center'),
                          (27, 85, '36.50', 'left', 'center')):
        ax[0].text(x, y, t, ha=h, va=v)
    ax[0].plot([0, 19.25], [66.5, 66.5], 'k--', lw=0.7)
    ax[0].plot([-32, 84], [0, 0], 'k', lw=1.2)
    for x, y in (((52, 52), (0, 66.5)), ((25, 25), (66.5, 103))):
        ax[0].annotate('', (x[0], y[0]), (x[1], y[1]),
                       arrowprops=dict(arrowstyle='<->', lw=0.7))
    for y, x in ((66.5, 19.25), (103, 14.8)):
        ax[0].plot([x, 54 if y < 100 else 27], [y, y], color='0.6', lw=0.5)
    ax[1].triplot(P[:, 0], P[:, 1], T, color='0.35', lw=0.5)
    ax[1].plot([-8, 78], [0, 0], 'k', lw=1.2)
    for a in ax:
        a.set_aspect('equal')
        a.axis('off')
        a.set_ylim(-13, 116)
    fig.savefig(FIGURES / 'koyna_section.pdf')
    P, T = dam_mesh(16)
    F = np.column_stack([dam_loads(P, T, WEIGHT, h)
                         for h in (0, 91.75)])
    U = solve_supported(assemble_stiffness(P, T, C), F, 34)
    fig, ax = plt.subplots(1, 3, figsize=(5.8, 2.6), layout='constrained',
                           gridspec_kw=dict(width_ratios=[1, 1, 1.55]))
    for k, t in enumerate(('empty', 'full')):
        Q = P + 1500 * U[:, k].reshape((-1, 2))
        ax[k].triplot(Q[:, 0], Q[:, 1], T, color='0.6', lw=0.25)
        ax[k].plot(*outline, 'k--', lw=0.8)
        ax[k].set_title(t, fontsize=9)
        ax[k].set_aspect('equal')
        ax[k].set_xlim(-16, 74)
        ax[k].set_ylim(-3, 106)
        ax[k].axis('off')
    for n, e in ((16, ':'), (32, '--'), (128, '-')):
        ax[2].plot(*base_stress(n), 'k' + e, lw=1, label=f'$n={n}$')
    W, x = 93.054, 35.49
    r = [-W / 70 * (1 + d * 6 * (x - 35) / 70) for d in (-1, 1)]
    ax[2].plot([0, 70], r, color='0.55', lw=2, label='beam', zorder=0)
    ax[2].axhline(0, color='k', lw=0.5)
    ax[2].set_xlabel('$x$ (m)')
    ax[2].set_ylabel(r'$\sigma_y$ on the base (MPa)')
    ax[2].spines[['top', 'right']].set_visible(False)
    ax[2].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / 'koyna_results.pdf')
    plt.close('all')


def koyna():
    """Koyna Dam: orderings, meshes, water levels, and figures."""
    koyna_orderings()
    koyna_meshes()
    koyna_figures()


SECTIONS = dict(hilbert=wilkinson_hilbert, conditioning=conditioning,
                indefinite=indefinite, lauchli=lauchli,
                sensitivity=sensitivity, updating=updating,
                tikhonov=constraints_tikhonov, toeplitz=toeplitz_circulant,
                fitting=fitting, poisson=poisson_error,
                fill_in=fill_in, orderings=orderings,
                network=network, image=image, pca=pca,
                restoration=restoration, pagerank=pagerank_example,
                koyna=koyna)

if __name__ == '__main__':
    for section in sys.argv[1:] or SECTIONS:
        print(f'\n--- {section}: {SECTIONS[section].__doc__}')
        SECTIONS[section]()
