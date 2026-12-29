"""Testa os códigos do volume 2."""
import numpy as np
from matrizes_autovalores import *


def _testa_caps2a8(rng):
    import os
    import scipy.sparse as sp
    from scipy.linalg import expm
    ig = lambda X, Y, t=1e-10: np.allclose(X, Y, atol=t*(1 + abs(np.asarray(Y)).max()), rtol=0)
    A3 = np.array([[4., 1, 0], [1, 3, 1], [0, 1, 2]])
    l1, um = 3 + np.sqrt(3), np.ones(3)
    c, r = gershgorin(A3)
    assert ig(c, [4, 3, 2]) and ig(r, [1, 2, 1])
    lam, kap = cond_autovalores(np.diag(np.arange(20, 0, -1.)) + 20*np.eye(20, k=1))
    assert 4e12 < kap.max() < 6e12
    lam, x, k = potencia(A3, um, 1e-10, 1000)
    assert ig(lam, l1) and k == 48
    assert ig(iter_inversa(A3, 4.7, um, 1e-12, 99)[0], l1)
    assert ig(iter_rayleigh(A3, um, 1e-14, 99)[0], l1)
    x = potencia(A3, um, 1e-14, 1000)[1]
    assert ig(np.sort(np.linalg.eigvals(deflacao_hous(A3, x)[0])), [3 - np.sqrt(3), 3])
    assert ig(np.diag(iter_subespacos(A3, np.eye(3), 90)[1]), [l1, 3, 3 - np.sqrt(3)])
    for r in range(60):
        n = int(rng.integers(2, 12))
        A = rng.standard_normal((n, n))
        if r > 45:
            A = np.round(A)
        H, Q = hess_hous(A)
        assert ig(Q @ H @ Q.T, A)
        T, Q, _ = schur_francis(A)
        assert ig(Q @ T @ Q.T, A) and ig(Q.T @ Q, np.eye(n)) and not np.tril(T, -2).any()
        Tc, Qc = schur_complexa(T, Q)
        X = Qc @ autovetores_tri(Tc)
        assert ig(Qc @ Tc @ Qc.conj().T, A) and not np.tril(Tc, -1).any()
        if r <= 45:
            assert ig(A @ X, X*np.diag(Tc), 1e-9)
        assert ig(np.trace(qr_translacao(H, 1)), np.trace(A))
        B, d = balanceia(A)
        assert ig(np.diag(d) @ B, A @ np.diag(d))
        S = np.triu(rng.standard_normal((n, n)))
        X = autovetores_tri(S)
        assert ig(S @ X, X @ np.diag(np.diag(S)), 1e-9)
        T, Q = S.copy(), np.eye(n)
        T, Q = troca_schur(T, Q, 0)
        assert ig(Q @ T @ Q.T, S) and ig(T[0, 0], S[1, 1])
        A = A + A.T
        e = np.linalg.eigvalsh(A)
        a, b, Q = tridiag_hous(A)
        d, X, _ = qr_tridiag(a, b, Q)
        assert ig(A @ X, X*d) and ig(np.sort(d), e)
        d, X, _ = jacobi_sim(A + 40*np.eye(n), 1e-15)
        assert ig(np.sort(d) - 40, e) and ig(X.T @ X, np.eye(n))
        d, X = dividir_conquistar(a, b)
        assert ig(Q @ X @ np.diag(d) @ X.T @ Q.T, A) and ig(X.T @ X, np.eye(n))
        k = int(rng.integers(1, n+1))
        assert ig(bissecao_tri(a, b, k, 0), e[k-1])
        C = rng.standard_normal((n+2, n))
        if r % 5 == 0:
            C[:, -1] = C[:, 0]
        U, s, V, _ = svd_golub_kahan(C)
        assert ig((U[:, :n]*s) @ V.T, C) and ig(U.T @ U, np.eye(n+2)) and s.min() >= 0
        if r % 5:
            U, s, V, _ = svd_jacobi(C, 1e-15)
            assert ig((U*s) @ V.T, C) and ig(U.T @ U, np.eye(n))
        B = C.T @ C + np.eye(n)
        lam, X = simetrico_gen(A, B)
        assert ig(A @ X, B @ X*lam, 1e-9) and ig(X.T @ B @ X, np.eye(n))
        B = rng.standard_normal((n, n))
        if r % 4 == 0:
            B[:, 0] = B[:, -1]
        S, T, Q, Z, _ = qz_simples(A, B)
        assert ig(Q @ S @ Z.conj().T, A) and ig(Q @ T @ Z.conj().T, B)
        assert ig(np.tril(S, -1), 0*A) and not np.tril(T, -1).any()
        assert ig(expm_pade(A), expm(A))
    A = rng.standard_normal((30, 30))
    Q, H = arnoldi(lambda x: A @ x, np.ones(30), 12)
    assert ig(A @ Q[:, :12], Q @ H)
    N = 20
    M = np.zeros((N+1, N+1), bool)
    M[1:N, 1:N] = True
    A, _ = laplaciano_regiao(M, 1/N)
    ex = 4*N**2*np.sin(np.arange(1, N)*np.pi/(2*N))**2
    ex = np.sort((ex[:, None] + ex).ravel())
    n = A.shape[0]
    b0 = rng.standard_normal(n)
    a, b, Q = lanczos(lambda x: A @ x, b0, 60, True)
    assert abs(np.linalg.eigvalsh(np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1))[-1] - ex[-1]) < 1e-6*ex[-1]
    lam, X, _ = lanczos_reinicio(lambda x: A @ x, b0, 2, 20, 1e-10)
    assert ig(lam[0], ex[-1]) and ig(A @ X, X*lam, 1e-8)
    # espaço de Krylov esgotado antes de m passos
    lam, X, _ = lanczos_reinicio(lambda x: x, np.ones(9), 1, 6, 1e-10)
    assert ig(lam, [1])
    dd = np.array([1, 1, 1, 2, 2, 3, 3, 3, 4, 4.])
    lam, X, _ = lanczos_reinicio(lambda x: dd*x, np.ones(10), 2, 6, 1e-10)
    assert ig(lam, [4, 3])
    lam, X, _ = inverte_desloca(A, sp.eye_array(n), 0, 1, 20)
    assert ig(lam[0], ex[0])
    G = sp.csc_matrix(sp.diags([1 + rng.random(n), .3*np.ones(n-1)], [0, -1]))
    lam, X, _ = inverte_desloca(A, G, 0, 4, 20)
    assert ig(A @ X, (G @ (G.T @ X))*lam, 1e-8)
    S = sp.random(300, 120, .05, random_state=1, format='csr')
    d, f, U, V = bidiag_lanczos(S, np.ones(120), 40)
    s = np.linalg.svd(np.diag(d) + np.diag(f[:-1], 1), compute_uv=False)
    assert ig(s[:2], np.linalg.svd(S.toarray(), compute_uv=False)[:2], 1e-6)
    L = np.zeros((5, 5))
    for i, j in ((2, 1), (3, 1), (3, 2), (1, 3), (1, 4), (3, 4), (5, 4)):
        L[i-1, j-1] = 1
    x, k = pagerank_potencia(L, .85, 1e-10)
    assert np.allclose(x, [.358, .191, .364, .038, .049], atol=6e-4) and k == 48
    E = np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'karate.txt'), int) - 1
    W = np.zeros((34, 34))
    W[E[:, 0], E[:, 1]] = W[E[:, 1], E[:, 0]] = 1
    v, lam = fiedler(W)
    assert abs(lam - .4685) < 1e-4 and min((v < 0).sum(), (v > 0).sum()) == 15
    # barragem: modos, participação e tensões
    P, T = malha_barragem(3)
    C = np.array([[1, .15, 0], [.15, 1, 0], [0, 0, .425]])/(1 - .15**2)
    K, m = monta_rigidez(P, T, C)[8:, 8:], massa_malha(P, T, 2.)[8:]
    assert ig(massa_malha(P, T, 2.)[0::2].sum(), 2*3588.975)
    l0, X0 = simetrico_gen(K.toarray(), np.diag(m))
    lam, X, _ = inverte_desloca(K, sp.diags_array(np.sqrt(m)).tocsc(), 0, 4, 20)
    assert ig(lam, l0[:4])
    r = np.tile([1., 0], len(m)//2)
    D, gam = resposta_espectral(np.sqrt(l0), X0, m, r, lambda w: 1 + 0*w)
    assert ig((gam**2).sum(), m[0::2].sum())
    assert ig(K @ D.sum(1), m*r)            # S_a = 1: carga estática M r
    U = np.column_stack([np.array([[0, 1.], [0, 0]]) @ P.T]).T.reshape(-1, 1)
    assert ig(tensoes_malha(P, T, C, U)[:, :, 0], [0, 0, C[2, 2]])


def teste():
    rng = np.random.default_rng(0)
    B, S = separa_triangular([[1, 1, 1], [0, 2, 2], [0, 0, 3]])
    assert np.allclose(S, [[1, 1, 1.5], [0, 1, 2], [0, 0, 1]])
    assert np.allclose(B, np.diag([1, 2, 3]))
    H, S = hess_gauss([[1, 3, 4], [2, 1, 0], [4, 0, 1]])
    assert np.allclose(H, [[1, 5.5, 3], [4, 1, 0], [0, 0, 1]])
    for _ in range(50):
        A = rng.standard_normal((7, 7))
        H, S = hess_gauss(A)
        assert np.allclose(A @ S, S @ H) and np.allclose(np.tril(H, -2), 0)
        U = np.triu(rng.standard_normal((4, 4))) + 5*np.eye(4)
        V = np.triu(rng.standard_normal((3, 3))) - 5*np.eye(3)
        C = rng.standard_normal((4, 3))
        X = sylvester_tri(U, V, C)
        assert np.allclose(U @ X - X @ V, C)
        n = rng.integers(2, 8)
        N = np.triu(rng.integers(-1, 2, (n, n)), 1)
        J, S = jordan_nilpotente(N)
        assert np.allclose(N @ S, S @ J) and np.linalg.matrix_rank(S) == n
    assert np.allclose(np.sort(np.linalg.eigvals(companheira([-6, 11, -6])).real), [1, 2, 3])
    _testa_caps2a8(rng)
    print('tudo certo')


if __name__ == '__main__':
    teste()
