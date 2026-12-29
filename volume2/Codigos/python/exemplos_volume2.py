"""Refaz os números dos exemplos do volume 2.

Uso: python exemplos_volume2.py [capítulo ...]
"""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, solve_banded
from matrizes_autovalores import *

norm = np.linalg.norm
np.set_printoptions(precision=4, suppress=True, linewidth=110)
A3 = np.array([[4., 1, 0], [1, 3, 1], [0, 1, 2]])
u3 = np.ones(3)


def tri(a, b):
    return np.diag(a) + np.diag(b, 1) + np.diag(b, -1)


def orto(Q):
    return norm(Q.T @ Q - np.eye(Q.shape[1]), 2)


def cap1():
    print(separa_triangular(np.array([[1., 1, 1], [0, 2, 2], [0, 0, 3]])))
    print(hess_gauss(np.array([[1., 3, 4], [2, 1, 0], [4, 0, 1]])))


def cap2():
    A = np.array([[1, .01, .01], [.01, 2, .01], [.01, .01, 3]])
    D = np.diag([.02, 1, 1])
    print(gershgorin(A), gershgorin(D @ A @ np.linalg.inv(D)))
    W = np.diag(np.arange(20, 0, -1.)) + 20*np.eye(20, k=1)
    lam, kap = cond_autovalores(W)
    i = np.argsort(lam.real)
    print('W20:', ['%.1e' % k for k in kap[i]])
    W[19, 0] = 1e-10
    print(np.sort_complex(np.linalg.eigvals(W)))
    B = np.array([[.9, 100], [0, .8]])
    print(['%d: %.4g' % (k, norm(np.linalg.matrix_power(B, k), 2))
           for k in (1, 2, 6, 10, 20, 50, 100)])
    x = np.array([1, .8, .4])
    x = x/norm(x)
    m = x @ A3 @ x
    r = norm(A3 @ x - m*x)
    lam, Q = np.linalg.eigh(A3)
    delta = m - lam[1]
    sen = norm(x - Q[:, 2]*(Q[:, 2] @ x))
    print('mu %.6f r %.4f erro %.4f r2/delta %.4f sen %.4f r/delta %.4f'
          % (m, r, lam[2]-m, r*r/delta, sen, r/delta))
    B = 2*np.eye(10) - np.triu(np.ones((10, 10)), 1)
    print('sep', np.linalg.svd(B - np.eye(10))[1][-1])


def cap3():
    l1 = 3 + np.sqrt(3)
    q = np.linalg.eigh(A3)[1][:, 2]
    sen = lambda x: norm(x - q*(q @ x))
    x = u3/norm(u3)
    for k in range(21):
        m = x @ A3 @ x
        if k % 5 == 0:
            print(k, '%.1e %.1e %.1e' % (abs(m-l1), sen(x), norm(A3 @ x - m*x)))
        x = A3 @ x
        x = x/norm(x)
    print('passos', potencia(A3, u3, 1e-10, 1000)[2],
          potencia(A3 - 2.1*np.eye(3), u3, 1e-10, 1000)[2])
    print('inversa', ['%.1e' % sen(iter_inversa(A3, 4.7, u3, 0, k)[1])
                      for k in range(1, 5)])
    for k in range(4):
        lam, x, _ = iter_rayleigh(A3, u3, 0, k)
        x = u3/norm(u3)
        for _ in range(k):
            m = x @ A3 @ x
            x = np.linalg.solve(A3 - m*np.eye(3), x)
            x = x/norm(x)
        m = x @ A3 @ x
        print('rayleigh', k, '%.15f %.1e %.1e' % (m, abs(m-l1), sen(x)))
    x = potencia(A3, u3, 1e-14, 1000)[1]
    B = deflacao_hous(A3, x)[0]
    print(B, np.linalg.eigvals(B))
    print(iter_subespacos(A3, np.eye(3), 10)[1])


def cap4():
    H = np.array([[4., 1, 2, 0], [1, 3, 1, 1], [0, 1, 2, 1], [0, 0, 1, 1]])
    for tipo in range(3):
        G, s = H, []
        for k in range(5):
            G = qr_translacao(G, tipo)
            s.append('%.1e' % abs(G[3, 2]))
        print('tipo', tipo, s)
    # um passo de Francis feito à mão
    H = np.array([[1., 0, 2, 1], [2, 3, 1, 2], [0, 2, 1, -2], [0, 0, 1, 1]])
    print('autovalores', np.linalg.eigvals(H))
    G, Q = H.copy(), np.eye(4)
    v, i = np.array([2., 1, 1]), slice(0, 3)
    semel_hous(G, Q, v, i, 0, 4)
    print('H_v0 H H_v0 (x9)\n', 9*G)
    v, _ = householder(G[1:4, 0])
    semel_hous(G, Q, v, slice(1, 4), 0, 4)
    print('v1', v, '\n', G)
    v, _ = householder(G[2:4, 1])
    semel_hous(G, Q, v, slice(2, 4), 0, 4)
    print('v2', v, '\n', G)
    M = H @ H - 2*H + 3*np.eye(4)
    U, R = np.linalg.qr(M)
    print('M\n', M, '\nexplícito\n', U.T @ H @ U)
    G, Q = H, np.eye(4)
    for k in range(7):
        (a, b), (c, d) = G[2:, 2:]
        G, Q = passo_francis(G, Q, 0, 3, a+d, a*d-b*c)
        print('passo', k+1, 'h21 %.1e h32 %.1e h43 %.1e' % tuple(abs(np.diag(G, -1))))
    T, Q, passos = schur_francis(H)
    Tc, Qc = schur_complexa(T, Q)
    X = Qc @ autovetores_tri(Tc)
    print('T\n', T, passos, '\nTc diag', np.diag(Tc), 'residuo %.1e'
          % norm(H @ X - X*np.diag(Tc), 2))
    print('X\n', X)
    # permutação cíclica, custo e precisão
    print(schur_francis(np.roll(np.eye(3), 1, axis=0))[2])
    g = np.random.default_rng(4)
    print('passos por autovalor', np.mean(
        [schur_francis(g.standard_normal((50, 50)))[2] for _ in range(10)])/50)
    A = g.standard_normal((100, 100))
    T, Q, _ = schur_francis(A)
    print('erro %.1e' % (norm(A @ Q - Q @ T, 2)/norm(A, 2)))
    for n in (5, 10, 15, 20):
        p = np.array([1], object)
        for j in range(1, n+1):
            p = np.append(p, 0) - j*np.append(0, p)
        C = companheira(p[:0:-1].astype(float))
        B, _ = balanceia(C)
        s = [n, '%.1e %.1e' % (norm(C, 2), norm(B, 2))]
        for M in (C, B):
            T, _, _ = schur_francis(M)
            e = np.linalg.eigvals(T)
            e = e[np.argsort(e.real)]
            s.append('%.1e' % max(abs(e - np.arange(1, n+1))))
        print(s)
    print(e)


def cap5():
    a, b = np.array([4., 3, 2, 1]), np.ones(3)
    T = tri(a, b)
    G, s = T, []
    for k in range(4):
        G = qr_translacao(G, 2)
        s.append('%.1e' % abs(G[3, 2]))
    print('b3', s, np.linalg.eigvalsh(T), [conta_menores(a, b, t) for t in (1, 2, 3, 4)])
    # duas rotações de Jacobi à mão
    A = np.array([[1., 2, 0], [2, 4, 1], [0, 1, 3]])
    off = lambda A: norm(A - np.diag(np.diag(A)))
    print('off2', off(A)**2, np.linalg.eigvalsh(A))
    for k in range(3):
        for p, q in ((0, 1), (0, 2), (1, 2)):
            z = (A[q, q] - A[p, p])/(2*A[p, q])
            t = (-1 if z >= 0 else 1)/(abs(z) + np.sqrt(1 + z*z))
            c = 1/np.sqrt(1 + t*t)
            G = np.eye(3)
            G[p, p] = G[q, q] = c
            G[p, q], G[q, p] = c*t, -c*t
            A = G @ A @ G.T
            print('(%d,%d) t %.4f off %.1e off2 %.4f' % (p+1, q+1, t, off(A), off(A)**2))
            if k == 0:
                print(A)
    # off por varredura
    g = np.random.default_rng(1)
    B = g.random((10, 10))
    B = B + B.T
    s = ['%.1e' % off(B)]
    for v in range(6):
        for p in range(9):
            for q in range(p+1, 10):
                z = (B[q, q] - B[p, p])/(2*B[p, q])
                t = (-1 if z >= 0 else 1)/(abs(z) + np.sqrt(1 + z*z))
                c = 1/np.sqrt(1 + t*t)
                G = c*np.array([[1, t], [-t, 1]])
                B[[p, q]] = G @ B[[p, q]]
                B[:, [p, q]] = B[:, [p, q]] @ G.T
        s.append('%.1e' % off(B))
    print('varreduras', s)
    C = np.array([[4., 1, 1], [1, 3, 1], [1, 1, 2]])
    D = np.diag([1e-8, 1, 1e-4])
    A = D @ C @ D
    a, b, Q = tridiag_hous(A)
    print('graduada %.12e %.12e' % (min(jacobi_sim(A, 1e-15)[0]), min(qr_tridiag(a, b, Q)[0])))
    n = 200
    a, b = 2*np.ones(n), -np.ones(n-1)
    ex = 4*np.sin(np.arange(1, n+1)*np.pi/(2*n+2))**2
    d, Q = dividir_conquistar(a, b)
    print('dc %.1e %.1e' % (max(abs(np.sort(d) - ex)), orto(Q)))
    d, Q, passos = qr_tridiag(a, b, np.eye(n))
    print('qr %.1e %.1e' % (max(abs(np.sort(d) - ex)), orto(Q)), passos)
    # comparação: a[i,j] = min(i,j)
    n = 100
    k = np.arange(1, n+1)
    A = np.minimum.outer(k, k).astype(float)
    ex = np.sort(1/(4*np.sin((2*k-1)*np.pi/(4*n+2))**2))
    nA = norm(A, 2)

    def mostra(nome, d, X):
        i = np.argsort(d)
        d, X = d[i], X[:, i]
        print('%-10s abs %.1e rel %.1e orto %.1e res %.1e' % (
            nome, max(abs(d - ex))/nA, max(abs(d - ex)/ex), orto(X),
            norm(A @ X - X*d, 2)/nA))
    a, b, Q = tridiag_hous(A)
    d, X, passos = qr_tridiag(a, b, Q)
    mostra('QR', d, X)
    d, X, v = jacobi_sim(A, 1e-15)
    mostra('Jacobi', d, X)
    d, V = dividir_conquistar(a, b)
    mostra('D&C', d, Q @ V)
    d = np.array([bissecao_tri(a, b, j, 0) for j in range(1, n+1)])
    V = np.zeros((n, n))
    ab = np.zeros((3, n))
    ab[0, 1:] = ab[2, :-1] = b
    x0 = np.random.default_rng(0).random(n)
    for j in range(n):
        ab[1] = a - d[j]
        x = x0
        for _ in range(3):
            x = solve_banded((1, 1), ab, x)
            x = x/norm(x)
        V[:, j] = x
    mostra('bissecao', d, Q @ V)
    print('passos QR', passos, 'varreduras', v, 'kappa %.1e' % (ex[-1]/ex[0]), ex[:2], ex[-1])


def cap6():
    e = 1e-9
    A = np.array([[1, 1], [e, 0], [0, e]])
    print('%.15e' % svd_golub_kahan(A)[1][1], np.linalg.eigvalsh(A.T @ A))
    B = np.array([[2., 2, 0], [0, 1, 1], [0, 0, .5]])
    print('sigma', np.linalg.svd(B)[1], np.linalg.eigvalsh(B.T @ B))
    M = B.copy()
    M[:, :2] = M[:, :2] @ np.array([[.6, -.8], [.8, .6]])
    print(M)
    for k, (i, j) in enumerate([((1, 0), 'l'), ((0, 2), 'c'), ((2, 1), 'l')]):
        if j == 'l':
            c, s = rot_givens(M[i[1], i[1]], M[i])
            G = np.array([[c, s], [-s, c]])
            M[i[1]:i[1]+2] = G @ M[i[1]:i[1]+2]
        else:
            c, s = rot_givens(M[0, 1], M[0, 2])
            G = np.array([[c, s], [-s, c]])
            M[:, 1:3] = M[:, 1:3] @ G.T
        print(j, M)
    for k in range(4):                       # repete o passo
        T = M.T @ M
        ev = np.linalg.eigvalsh(T[1:, 1:])
        tau = ev[np.argmin(abs(ev - T[2, 2]))]
        c, s = rot_givens(T[0, 0]-tau, T[0, 1])
        G = np.array([[c, s], [-s, c]])
        M[:, :2] = M[:, :2] @ G.T
        c, s = rot_givens(M[0, 0], M[1, 0])
        M[:2] = np.array([[c, s], [-s, c]]) @ M[:2]
        c, s = rot_givens(M[0, 1], M[0, 2])
        M[:, 1:] = M[:, 1:] @ np.array([[c, s], [-s, c]]).T
        c, s = rot_givens(M[1, 1], M[2, 1])
        M[1:] = np.array([[c, s], [-s, c]]) @ M[1:]
        print('passo', k+2, 'f1 %.1e f2 %.1e' % (M[0, 1], M[1, 2]), 'd', np.diag(M))
    C = np.array([[1., 1, 1], [1, 2, 3], [1, 3, 6], [1, 4, 10]])
    A = C @ np.diag([1e-10, 1, 1e-5])
    print('%.13e %.13e' % (svd_jacobi(A, 1e-15)[1][2], svd_golub_kahan(A)[1][2]))
    K = np.array([[2., -1, 0], [-1, 2, -1], [0, -1, 1]])
    print(simetrico_gen(K, np.diag([1, 1, .5]))[0])
    A = np.array([[1., 1, 2], [3, 1, 0], [4, 2, 1]])
    B = np.array([[2., 1, 2], [0, 5, 0], [0, 0, 5]])
    l = slice(1, 3)
    G = np.array([[.6, .8], [-.8, .6]])
    A[l], B[l] = G @ A[l], G @ B[l]
    print(A, '\n', B)
    A[:, l], B[:, l] = A[:, l] @ G.T, B[:, l] @ G.T
    print(A, '\n', B)
    A = np.array([[1., 2, 3], [4, 5, 6], [7, 8, 10]])
    B = np.array([[1., 0, 1], [0, 1, 1], [1, 1, 2]])
    S, T, Q, Z, _ = qz_simples(A, B)
    print('qz', np.diag(S), np.diag(T))


def cap7():
    N = 50
    I, T = sp.eye_array(N), sp.diags_array([-1., 2, -1], offsets=[-1, 0, 1], shape=(N, N))
    A = (sp.kron(I, T) + sp.kron(T, I)).tocsc()
    s = 4*np.sin(np.arange(1, N+1)*np.pi/(2*N+2))**2
    ex = np.sort((s[:, None] + s).ravel())
    g = np.random.default_rng(4)
    b0 = g.standard_normal(N*N)
    a, b, Q = lanczos(lambda x: A @ x, b0, 120, True)
    x, kp = b0/norm(b0), 1
    for k in (20, 40, 80, 120):
        while kp < k:
            x = A @ x
            x = x/norm(x)
            kp += 1
        t = np.linalg.eigvalsh(tri(a[:k], b[:k-1]))[-1]
        print(k, '%.1e %.1e' % (ex[-1] - t, ex[-1] - x @ (A @ x)))
    d = np.append(np.linspace(0, 1, 199), 2)
    for r in (False, True):
        a, b, Q = lanczos(lambda x: d*x, np.ones(200), 60, r)
        for k in (10, 20, 30, 60):
            t = np.linalg.eigvalsh(tri(a[:k], b[:k-1]))[::-1]
            print(r, k, '%.1e' % orto(Q[:, :k]), t[:3])
    lam, X, npr = lanczos_reinicio(lambda x: A @ x, b0, 4, 20, 1e-10)
    print('reinicio', lam, npr, '%.1e' % norm(A @ X - X*lam, 2))
    lam, X, npr = inverte_desloca(A, sp.eye_array(N*N), 0, 6, 20)
    print('inverte', ['%.5f' % l for l in lam], npr, '%.1e' % max(abs(lam - ex[:6])))
    # Arnoldi: convecção-difusão
    for gam in (0, .2):
        C = sp.diags_array([-1.-gam, 2, -1+gam], offsets=[-1, 0, 1], shape=(N, N))
        B = (sp.kron(I, C) + sp.kron(T, I)).tocsr()
        c = np.cos(np.arange(1, N+1)*np.pi/(N+1))
        e1 = 2 - 2*np.sqrt(1-gam**2)*c
        l1 = max(e1) + max(s)
        Q, H = arnoldi(lambda x: B @ x, b0, 120)
        # condição do autovalor: D diagonal simetriza C
        w = np.sin(np.arange(1, N+1)*np.pi/(N+1))
        r = np.sqrt((1+gam)/(1-gam))**np.arange(1, N+1)
        kap = norm(w*r)*norm(w/r)/(w @ w)
        print('gamma', gam, 'lam1 %.6f kappa %.3g' % (l1, kap))
        for k in (20, 40, 80, 120):
            t, S = np.linalg.eig(H[:k, :k])
            i = np.argmax(t.real)
            print(k, '%.6f%+.0ei erro %.1e res %.1e' % (t[i].real, t[i].imag, abs(t[i]-l1), H[k, k-1]*abs(S[-1, i])))
    S = sp.random(2000, 800, .005, random_state=3, format='csr')
    d, f, U, V = bidiag_lanczos(S, np.ones(800), 40)
    print('svd', S.nnz, *('%.6f' % z for z in np.linalg.svd(np.diag(d) + np.diag(f[:-1], 1))[1][:3]))
    print('svd', *('%.6f' % z for z in np.linalg.svd(S.toarray(), compute_uv=False)[:3]))


def cap8():
    n = 5
    K = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    K[-1, -1] = 1
    l, X = simetrico_gen(K, np.eye(n))
    print(np.sqrt(l), 2*np.sin((2*np.arange(1, 6)-1)*np.pi/22))
    O, I = np.zeros((n, n)), np.eye(n)
    S, T, _, _, _ = qz_simples(np.block([[O, I], [-K, -.1*K]]), np.block([[I, O], [O, I]]))
    print(np.diag(S)/np.diag(T))
    A = np.array([[-1., 100], [0, -2]])
    print([(t, '%.3g' % norm(expm_pade(t*A), 2)) for t in (.1, .7, 2, 5)])
    g = np.random.default_rng(5)
    m = 0
    for _ in range(100):
        A = g.standard_normal((5, 5))*10*g.random()
        E = expm(A)
        m = max(m, norm(expm_pade(A) - E)/norm(E))
    print('expm %.1e' % m)
    for N in (20, 40, 80):
        M = np.zeros((N+1, N+1), bool)
        M[1:N, 1:N] = True
        A, _ = laplaciano_regiao(M, 1/N)
        print('quadrado', N, '%.4f' % inverte_desloca(A, sp.eye_array(A.shape[0]), 0, 1, 20)[0][0])
    for N in (20, 40, 80, 160):
        M = np.zeros((2*N+1, 2*N+1), bool)
        M[1:-1, 1:-1] = True
        M[N:, N:] = False
        A, _ = laplaciano_regiao(M, 1/N)
        lam = inverte_desloca(A, sp.eye_array(A.shape[0]), 0, 4, 20)[0]
        print('L', N, A.shape[0], lam, 'erro %.5f' % (lam[0] - 9.6397238))
    # rede do Volume 1: (j, i) = link de j para i
    L = np.zeros((5, 5))
    for j, i in ((1, 2), (1, 3), (2, 3), (3, 1), (4, 1), (4, 3), (4, 5)):
        L[i-1, j-1] = 1
    for alfa in (.85, .5):
        print('pagerank', alfa, *pagerank_potencia(L, alfa, 1e-10))
    n = 20000
    i, j = (n*g.random(8*n)**2).astype(int), (n*g.random(8*n)).astype(int)
    R = sp.csr_array((np.ones(8*n), (i, j)), shape=(n, n))
    R.data[:] = 1
    print('rede', R.nnz, pagerank_potencia(R, .85, 1e-8)[1])
    E = np.loadtxt(Path(__file__).parent/'karate.txt', int) - 1
    W = np.zeros((34, 34))
    W[E[:, 0], E[:, 1]] = W[E[:, 1], E[:, 0]] = 1
    v, lam = fiedler(W)
    v = v if v[0] < 0 else -v
    g1 = v < 0
    print('fiedler %.4f' % lam, g1.sum(), 'corte', W[g1][:, ~g1].sum(), 'v3 %.3f' % v[2], np.sort(abs(v))[:4])


if __name__ == '__main__':
    for c in sys.argv[1:] or '12345678':
        print('=== Capítulo', c)
        globals()['cap' + c]()
