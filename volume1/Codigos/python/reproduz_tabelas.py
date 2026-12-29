"""Refaz os números, as tabelas e as figuras calculadas dos
Capítulos 4 e 5 com os códigos do livro.

Uso, nesta pasta:
    python reproduz_tabelas.py               todas as seções
    python reproduz_tabelas.py hilbert pca   só as escolhidas

As seções 'imagem', 'restauracao', 'preenchimento' e 'koyna'
regravam imagens na pasta Figuras. Requer NumPy, SciPy e Matplotlib. Os
últimos algarismos dos erros de arredondamento dependem do
computador e da versão das bibliotecas.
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

from matrizes_especiais import *

FIGURAS = Path(__file__).resolve().parents[2] / 'Figuras'


def wilkinson(n):
    W = np.eye(n) - np.tril(np.ones((n, n)), -1)
    W[:, -1] = 1
    return W


def distancias(n):
    i = np.arange(n)
    return np.abs(i[:, None] - i[None, :]).astype(float)


def poisson(n):
    T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    return np.kron(np.eye(n), T) + np.kron(T, np.eye(n))


def erro(xc, x):
    return norm(xc - x) / norm(x)


def residuo(A, xc, b):
    return norm(b - A @ xc) / (norm(A, 2) * norm(xc))


def resolve_chol(G, b):
    return subst_regressiva(G.T, subst_progressiva(G, b))


# ------------------------------------------------- Capítulo 4
def wilkinson_hilbert():
    """Crescimento em W_60, condicionamento de H_n, refinamento."""
    W, x = wilkinson(60), np.ones(60)
    b = W @ x
    print(f'W_60: kappa_2 = {cond(W):.1f}')
    for passos in (0, 1, 2):
        print(f'  {passos} passo(s): {erro(refinamento(W, b, passos), x):.2g}')
    for n in (4, 8, 12):
        H, x = hilbert(n), np.ones(n)
        b = H @ x
        xc = resolve_plu(H, b)
        print(f'H_{n}: kappa_2 = {cond(H):.1e}, erro = {erro(xc, x):.1e}, '
              f'resíduo = {residuo(H, xc, b):.1e}, '
              f'refinado = {erro(refinamento(H, b, 1), x):.1e}')


def condicao():
    """Escalamento e estimativa de kappa_1."""
    M = 1e20
    A, b = np.array([[1, M], [1, 1]]), np.array([M, 2.0])
    B, d = equilibra(A)
    print('sem escalamento:', resolve_plu(A, b),
          ' com:', resolve_plu(B, d * b),
          f' kappa_inf(B) = {cond(B, np.inf):.2f}')
    n = 60
    T = np.eye(n) - np.triu(np.ones((n, n)), 1)
    Ti = np.eye(n) + sum(2.0**(k - 1) * np.eye(n, k=k)
                         for k in range(1, n))
    V = np.linspace(0, 1, 12)[:, None] ** np.arange(12)
    W, F = wilkinson(60), distancias(100)
    for nome, A, Ai in (('T_60', T, Ti), ('W_60', W, inv(W)),
                        ('H_4', hilbert(4), invhilbert(4)),
                        ('H_8', hilbert(8), invhilbert(8)),
                        ('H_12', hilbert(12), invhilbert(12)),
                        ('F_100', F, inv(F)),
                        ('Vandermonde', V, inv(V))):
        k, c = norm(A, 1) * norm(Ai, 1), estima_cond1(A, *lu_pivo(A))
        print(f'{nome:12s} kappa_1 = {k:.1e}  estimativa = {c:.1e}  '
              f'razão = {c / k:.2f}')


def indefinidas():
    """Matrizes simétricas indefinidas."""
    A = np.array([[1e-20, 1], [1, 1]])
    print('pivô pequeno:', resolve_ldlt(A, np.array([1.0, 2])))
    for n in (10, 100, 400):
        A, x = distancias(n), np.ones(n)
        L, D, p = ldlt_bk(A)
        e = np.linalg.eigvalsh(D)
        print(f'F_{n}: inércia ({np.sum(e > 0)}, {np.sum(e < 0)}), '
              f'blocos 2x2: {np.count_nonzero(np.diag(D, -1))}, '
              f'erro = {erro(resolve_ldlt(A, A @ x), x):.1e}')
    x = np.ones(100)
    for delta in (1e-2, 1e-6, 1e-10):
        A = distancias(100) + delta * np.eye(100)
        b = A @ x
        F = lu_simples(A)
        y = subst_progressiva(np.tril(F, -1) + np.eye(100), b)
        x1 = subst_regressiva(np.triu(F), y)
        print(f'delta = {delta:.0e}: sem trocas = {erro(x1, x):.1e}, '
              f'Bunch-Kaufman = {erro(resolve_ldlt(A, b), x):.1e}, '
              f'PA = LU = {erro(resolve_plu(A, b), x):.1e}, '
              f'kappa_2 = {cond(A):.1e}')


def lauchli():
    """Perda de ortogonalidade."""
    e = 1e-8
    A = np.array([[1, 1, 1], [e, 0, 0], [0, e, 0], [0, 0, e]])
    print(f'kappa_2 = {cond(A):.1e}')
    for nome, Q in (('GS clássico', gram_schmidt(A, False)[0]),
                    ('GS modificado', gram_schmidt(A, True)[0]),
                    ('Householder', qr_householder(A)[0])):
        print(f'{nome}: {norm(np.eye(Q.shape[1]) - Q.T @ Q, 2):.1e}')
    print('mínimos quadrados:', mq_householder(A, np.array([3, e, e, e])))


def sensibilidade():
    """Resíduo e sensibilidade; norma mínima; posto incompleto."""
    k = np.arange(9)
    A, x = (20.0 + k)[:, None] ** np.arange(4), np.ones(4)
    w = np.array([1, -8, 28, -56, 70, -56, 28, -8, 1.0])
    G = cholesky_simples(A.T @ A)
    print(f'kappa_2 = {cond(A):.1e}, kappa_2 u = {cond(A) * 2**-53:.1e}')
    for theta in (0, 1e2, 1e3, 1e4):
        b = A @ x + theta * w
        r = theta * norm(w) / (norm(A, 2) * norm(x))
        print(f'theta = {theta:.0e}: razão = {r:.2g}, '
              f'QR = {erro(mq_householder(A, b), x):.1e}, '
              f'normais = {erro(resolve_chol(G, A.T @ b), x):.1e}')
    print('norma mínima:', norma_minima(np.array([[3, 0, 4], [5, 3, 0.0]]),
                                        np.array([25, 40.0])))


def atualizacao():
    """Atualização de fatores."""
    A = np.array([[1.0, 0, 1], [1, 1, 2], [1, 2, 4]])
    G0, x = cholesky_simples(A.T @ A), np.array([1.0, 3, 5])
    G = chol_soma(G0, x)
    print('G^T =', G0.T.round(4).tolist())
    print('reta com (3,5):', subst_regressiva(G[:2, :2].T, G[2, :2]),
          f' resíduo^2 = {G[2, 2]**2:.4f},'
          f' volta: {norm(chol_subtrai(G, x) - G0):.1e}')
    n = 50
    k = np.arange(1, n + 1)
    B = hilbert(n) + np.eye(n)
    Q, R = qr_householder(B)
    for j in range(1, 1001):
        u, v = np.cos(j * k) / n, np.sin(j * k + 1) / n
        Q, R = qr_posto1(Q, R, u, v)
        B += np.outer(u, v)
    print(f'1000 atualizações: {norm(B - Q @ R, 2) / norm(B, 2):.1e}, '
          f'{norm(np.eye(n) - Q.T @ Q, 2):.1e}')


def restricoes_tikhonov():
    """Restrições de igualdade e regularização."""
    A, b = np.array([[1.0, 0], [1, 1], [1, 2]]), np.array([1.0, 2, 4])
    C, d = np.array([[1.0, 1]]), np.array([2.0])
    print('reta por (1,2):', mq_restricoes(A, b, C, d))
    K = np.block([[A.T @ A, C.T], [C, np.zeros((1, 1))]])
    print('por Lagrange:  ', resolve_ldlt(K, np.concatenate([A.T @ b, d])))
    H, x = hilbert(12), np.ones(12)
    b = H @ x + 1e-6 * (-1.0) ** np.arange(1, 13)
    s = np.linalg.svd(H, compute_uv=False)
    for mu in (0, 1e-8, 1e-6, 1e-4, 1e-2, 1):
        xm = tikhonov(H, b, mu) if mu > 0 else resolve_plu(H, b)
        k = np.sqrt((s[0]**2 + mu**2) / (s[-1]**2 + mu**2))
        print(f'mu = {mu:.0e}: kappa_2 = {k:.1e}, erro = {erro(xm, x):.1e}, '
              f'resíduo = {norm(b - H @ xm):.1e}')


def toeplitz_circulante():
    """Circulantes por FFT e Toeplitz por Levinson."""
    c, b = np.array([4.0, -1, 0, -1]), np.array([1.0, 0, 0, 0])
    print('24 x =', 24 * resolve_circulante(c, b))
    z = np.cos(np.arange(1, 1025.0)**2)
    print(f'fft_recursiva: {erro(fft_recursiva(z), np.fft.fft(z)):.1e}')
    print('levinson:', *levinson_toeplitz(np.array([2.0, -1, 0]), np.ones(3)))
    x = np.ones(500)
    for s in (1, 2, 3, 3.5):
        t = np.exp(-(np.arange(500) / s)**2)
        T = toeplitz(t)
        b = T @ x
        x1 = levinson_toeplitz(t, b)[0]
        x2 = resolve_chol(cholesky_simples(T), b)
        print(f's = {s}: kappa_2 = {cond(T):.1e}, Levinson '
              f'{residuo(T, x1, b):.1e} {erro(x1, x):.1e}, Cholesky '
              f'{residuo(T, x2, b):.1e} {erro(x2, x):.1e}')


# ------------------------------------------------- Capítulo 5
def ajuste():
    """Ajuste polinomial, centralização, restrição e atualização."""
    t = np.arange(2000.0, 2021)
    A = np.column_stack([np.ones(21), t])
    Ac = np.column_stack([np.ones(21), t - t.mean()])
    print(f'centralização: {cond(A):.1e} -> {cond(Ac):.2g}')
    t0 = np.linspace(0, 1, 100)
    for nome, t in (('[0,1]', t0), ('[-1,1]', 2 * t0 - 1)):
        for grau in (5, 10, 14):
            A, c = t[:, None] ** np.arange(grau + 1), np.ones(grau + 1)
            y = A @ c
            try:
                G = cholesky_simples(A.T @ A)
                en = f'{erro(resolve_chol(G, A.T @ y), c):.1e}'
            except ValueError:
                en = 'Cholesky falha'
            print(f'{nome} grau {grau}: kappa_2 = {cond(A):.1e}, '
                  f'QR = {erro(mq_householder(A, y), c):.1e}, normais = {en}')
    t, y = np.arange(-2.0, 3), np.array([3.0, 1, 0, 1, 4])
    A = t[:, None] ** np.arange(3)
    print('35 c =', 35 * ajuste_polinomial(t, y, 2))
    R = qr_householder(np.column_stack([A, y]))[1]
    G = chol_soma(R[:4].T, np.array([1.0, 3, 9, 8]))
    print('com (3,8): 28 c =', 28 * subst_regressiva(G[:3, :3].T, G[3, :3]),
          f' resíduo = {abs(G[3, 3]):.4f}')
    print('com p(0) = 0:', mq_restricoes(A, y, np.array([[1.0, 0, 0]]),
                                         np.zeros(1)))


def poisson_erro():
    """Poisson por Cholesky em banda e pela transformada de senos."""
    f = lambda x, y: 2 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
    for nome, resolve, malhas in (
            ('banda', lambda n: poisson2d(f, n)[0], (10, 20, 40, 80)),
            ('senos', lambda n: poisson_rapida(f, n), (80, 1023))):
        for n in malhas:
            s = np.sin(np.pi * np.arange(1, n + 1) / (n + 1))
            e = np.abs(resolve(n) - np.outer(s, s)).max()
            print(f'{nome}, n = {n}: erro = {e:.1e}, '
                  f'erro/h^2 = {e * (n + 1)**2:.2f}')
    d = np.abs(poisson2d(f, 80)[0] - poisson_rapida(f, 80)).max()
    print(f'diferença, n = 80: {d:.1e}')


def preenchimento():
    """Entradas não nulas de G para n = 20 e figura."""
    n = 20
    A = poisson(n)
    N = n * n
    print(f'tril(A): {np.count_nonzero(np.tril(A))}, '
          f'banda: {N * (n + 1) - n * (n + 1) // 2}')
    q, p = np.random.default_rng(1).permutation(N), grau_minimo(A)
    for nome, o in (('natural', np.arange(N)), ('aleatória', q),
                    ('grau mínimo', p)):
        c = eliminacao_simbolica(A[np.ix_(o, o)]) + 1
        print(f'{nome}: {c.sum()}')
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.9))
    G1 = np.linalg.cholesky(A)
    G2 = np.linalg.cholesky(A[np.ix_(p, p)])
    for eixo, M, nome in zip(eixos, (A, G1, G2),
                             ('A', 'G, ordem natural', 'G, grau mínimo')):
        M = np.abs(M) > 1e-14
        eixo.spy(M, markersize=0.9, color='black')
        eixo.set_title(f'{nome}: {M.sum()}', fontsize=12)
        eixo.tick_params(labelsize=9, top=False, labeltop=False,
                         bottom=True, labelbottom=True)
    fig.tight_layout()
    fig.savefig(FIGURAS / 'poisson_spy.png', dpi=200)


def ordenacoes():
    """Entradas de G e flops de Cholesky para quatro ordenações."""
    for n in (15, 31, 63):
        A = poisson(n)
        r = reverse_cuthill_mckee(sparse.csr_array(A), symmetric_mode=True)
        V = np.arange(n * n).reshape((n, n), order='F')
        for nome, p in (('natural', np.arange(n * n)),
                        ('Cuthill-McKee', r),
                        ('grau mínimo', grau_minimo(A)),
                        ('dissecção', dissecao_aninhada(V))):
            c = eliminacao_simbolica(A[np.ix_(p, p)]) + 1
            print(f'n = {n}, {nome}: {c.sum()} entradas, '
                  f'{(c**2).sum() / 1000:.0f} mil flops', flush=True)


def rede():
    """Ponte de Wheatstone."""
    de, para = [1, 1, 2, 2, 3, 0], [2, 3, 3, 0, 0, 1]
    u, f = np.array([0, 0, 0, 0, 0, 10.0]), np.zeros(3)
    r = np.array([1.0, 2, 1, 2, 1, 1])
    z, v = rede_eletrica(de, para, r, u, f)
    print('6 z =', 6 * z, ' 6 v =', 6 * v)
    B = np.array([[1, -1, 0], [1, 0, -1], [0, 1, -1],
                  [0, 1, 0], [0, 0, 1], [-1, 0, 0.0]])
    K = np.block([[np.diag(r), B], [B.T, np.zeros((3, 3))]])
    e = np.linalg.eigvalsh(ldlt_bk(K)[1])
    print(f'inércia de K: ({np.sum(e > 0)}, {np.sum(e < 0)})')
    G = cholesky_simples(B.T @ np.diag(1 / r) @ B)
    G = chol_subtrai(G, np.array([0, 1.0, -1]) / np.sqrt(r[2]))
    print('sem o ramo 3: v =', resolve_chol(G, f - B.T @ (u / r)))
    for r3 in (1e-4, 1e-8, 1e-12, 1e-15, 0):
        r[2] = r3
        z, zn = rede_eletrica(de, para, r, u, f)[0][2], np.nan
        if r3 > 0:
            G = cholesky_simples(B.T @ np.diag(1 / r) @ B)
            w = resolve_chol(G, f - B.T @ (u / r))
            zn = (w[1] - w[2]) / r3
        print(f'r3 = {r3:.0e}: z3 (K) = {z:.9f}, z3 (potenciais) = {zn:.9f}')


def imagem_sintetica(n=200):
    X, Y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1))
    A = 0.5 + 0.3 * (np.sin(2 * np.pi * 4 * X / n)
                     * np.sin(2 * np.pi * 3.5 * Y / n))
    A[(X - 100)**2 + (Y - 100)**2 <= 50**2] = 0.9
    A[20:80, 135:175] = 0.1
    return A


def grava(X, nome):
    """Grava X, com valores de 0 a 1, em tons de cinza."""
    plt.imsave(FIGURAS / nome, np.clip(X, 0, 1), cmap='gray',
               vmin=0, vmax=1)


def imagem():
    """Compressão de imagem pela SVD, com as figuras."""
    A = imagem_sintetica()
    m, n = A.shape
    s = np.linalg.svd(A, compute_uv=False)
    for k in (1, 5, 10, 20, 40):
        E = A - aproximacao_posto(A, k)
        print(f'k = {k}: erro_F = {norm(E) / norm(A):.2g}, '
              f'memória = {k * (m + n + 1) / (m * n):.0%}, '
              f'erro_2 - sigma = {norm(E, 2) - s[k]:.0e}')
    grava(A, 'svd_imagem_orig.png')
    for k in (5, 20):
        grava(aproximacao_posto(A, k), f'svd_imagem_{k}.png')


def pca():
    """Componentes principais."""
    g = np.random.default_rng(1)
    s = g.standard_normal(200)
    X = (np.array([5.0, -1, 2]) + np.outer(s, [2, 1, -1])
         + 0.2 * g.standard_normal((200, 3)))
    U, s, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    print('valores singulares:', s.round(1),
          f' explicada: {s[0]**2 / np.sum(s**2):.1%}',
          ' v1 =', (Vt[0] * np.sign(Vt[0, 0])).round(3))


def restauracao():
    """Restauração de imagem e de sinal, com as figuras."""
    g = np.random.default_rng(1)
    A, n = imagem_sintetica(), 200
    d = np.minimum(np.arange(n), n - np.arange(n))
    c = np.exp(-d**2 / (2 * 1.5**2))
    c /= c.sum()
    C = toeplitz(c)
    R = 1e-3 * g.standard_normal((n, n))
    B = C @ A @ C.T + R
    print(f'kappa_2 = {cond(C)**2:.1e}, borrada: {erro(B, A):.3f}, '
          f'ruído: {norm(R):.3f}')
    grava(B, 'borrada.png')
    for mu, nome in ((0, 'restaurada_0.png'), (1e-3, ''), (1e-2, ''),
                     (3e-2, 'restaurada_mu.png'), (1e-1, '')):
        X = restaura_imagem(B, c, mu)
        print(f'mu = {mu:.0e}: erro = {erro(X, A):.2g}, '
              f'resíduo = {norm(C @ X @ C.T - B):.3g}')
        if nome:
            grava(X, nome)
    s = np.arange(1, n + 1) / n
    x = ((s > 0.2) & (s < 0.4)).astype(float)
    x += ((s > 0.55) & (s < 0.9)) * np.sin(np.pi * (s - 0.55) / 0.35)**2
    t = np.exp(-np.arange(n)**2 / (2 * 2**2))
    t /= t[0] + 2 * t[1:].sum()
    T = toeplitz(t)
    b = T @ x + 1e-3 * g.standard_normal(n)
    print(f'sinal: kappa_2 = {cond(T):.1e}, borrado: {erro(b, x):.3f}')
    for mu in (0, 1e-3, 1e-2, 3e-2, 1e-1):
        tm = t.copy()
        tm[0] += mu
        y = levinson_toeplitz(tm, b)[0]
        print(f'  mu = {mu:.0e}: erro = {erro(y, x):.2g}')


def pagerank_exemplo():
    """PageRank com cinco páginas."""
    L = np.zeros((5, 5))
    for j, i in ((1, 2), (1, 3), (2, 3), (3, 1), (4, 1), (4, 3), (4, 5)):
        L[i-1, j-1] = 1                  # j aponta para i
    for alfa in (0.85, 0.5):
        print(f'alfa = {alfa}:', pagerank(L, alfa).round(3))
    L[3, 4] = 1
    print('com 5 -> 4:', pagerank(L, 0.85).round(3))


def tensoes(P, T, C, u):
    """Tensões (sigma_x, sigma_y, tau), em MPa, em cada triângulo."""
    return np.array([triangulo_elastico(P[t], C)[1]
                     @ np.column_stack([u[2*t], u[2*t+1]]).flatten()
                     for t in T]) / 1000


def tracao(s):
    """Maior tensão principal."""
    return (s[:, 0] + s[:, 1]) / 2 + np.hypot((s[:, 0] - s[:, 1]) / 2, s[:, 2])


def koyna():
    """Barragem de Koyna: ordenações, malhas, níveis e figuras."""
    Y, nu, peso = 31027e3, 0.15, 2643 * 9.81 / 1000
    C = Y / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0],
                                    [0, 0, (1 - nu) / 2]])
    for n in (8, 16, 32):
        P, T = malha_barragem(n)
        m = 2 * (n + 1)
        A = monta_rigidez(P, T, C)[m:, m:].toarray()
        N = len(A)
        g = np.arange(N).reshape((3 * n, n + 1, 2))
        for nome, p in (('por linhas', np.arange(N)),
                        ('por colunas', g.transpose(1, 0, 2).flatten()),
                        ('grau mínimo', grau_minimo(A))):
            c = eliminacao_simbolica(A[np.ix_(p, p)]) + 1
            print(f'n = {n}, {nome}: N = {N}, {c.sum()} entradas, '
                  f'{(c**2).sum() / 1000:.0f} mil flops', flush=True)
        print(f'  triângulo de A: {np.sum(np.tril(A) != 0)}, '
              f'kappa_2 = {cond(A):.1e}' if n < 32 else '')
    niveis = (0, 103 / 2, 91.75, 103)
    base = {}
    for n in (8, 16, 32, 64, 128):
        P, T = malha_barragem(n)
        m = 2 * (n + 1)
        K = monta_rigidez(P, T, C)
        F = np.column_stack([forcas_barragem(P, T, peso, h)
                             for h in niveis])
        U = resolve_apoiado(K, F, m)
        R = K @ U - F
        s = tensoes(P, T, C, U[:, 2])
        meio = np.any(T == n * (n + 1), axis=1)
        pe = np.any(T == 0, axis=1)
        g = P[T].mean(axis=1)
        a = np.array([np.linalg.det(np.column_stack([np.ones(3), P[t]]))
                      for t in T]) / 2
        z = np.hypot(g[:, 0], g[:, 1]) < 7
        media = tracao(s)[z] @ a[z] / a[z].sum()
        A = K[m:, m:]
        n2 = sparse.linalg.eigsh(A, 1, return_eigenvectors=False)[0]
        e = norm(R[m:, 2]) / (n2 * norm(U[:, 2]))
        print(f'n = {n}: N = {len(U) - m}, crista = '
              f'{1000 * U[-m, 2]:.3f} mm, sigma_y a meia altura = '
              f'{s[meio, 1].mean():.3f}, tração no pé = '
              f'{tracao(s)[pe].max():.2f}, média = {media:.3f}, '
              f'resíduo = {e:.1e}',
              flush=True)
        b = np.flatnonzero(np.arange(len(T)) < n)   # T sobre a base
        base[n] = P[T[b], 0].mean(axis=1), s[b, 1]
        if n == 64:
            x, V = P[:n+1, 0], R[1:m:2]
            for k, h in enumerate(niveis):
                print(f'  nível {h}: crista = {1000 * U[-m, k]:.2f} mm, '
                      f'reação = {V[:, k].sum() / 1000:.2f} MN, empuxo = '
                      f'{-R[0:m:2, k].sum() / 1000:.2f} MN, '
                      f'x = {x @ V[:, k] / V[:, k].sum():.2f} m')
            v = tensoes(P, T, C, U[:, 0])
            i = np.argmax(tracao(v))
            print(f'  vazia: maior tração {tracao(v)[i]:.2f} MPa em '
                  f'{P[T[i]].mean(axis=0).round(1)}')
    figuras_koyna(C, peso, base)


def figuras_koyna(C, peso, base):
    borda = np.array([[0, 0], [70, 0], [19.25, 66.5], [14.8, 103],
                      [0, 103], [0, 0]]).T
    agua = dict(color='#d3e3ee', lw=0)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9,
                         'mathtext.fontset': 'dejavuserif',
                         'pdf.fonttype': 42})
    P, T = malha_barragem(6)
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 3.0), layout='constrained')
    ax[0].fill([-32, 0, 0, -32], [0, 0, 91.75, 91.75], **agua)
    ax[0].plot(*borda, 'k', lw=1.2)
    ax[0].annotate('', (-3, 0), (-3, 91.75),
                   arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax[0].text(-6, 46, '91,75', rotation=90, va='center', ha='right')
    for x, y, t, h, v in ((7.4, 106, '14,80', 'center', 'bottom'),
                          (35, -4, '70,00', 'center', 'top'),
                          (9.6, 68, '19,25', 'center', 'bottom'),
                          (54, 33, '66,50', 'left', 'center'),
                          (27, 85, '36,50', 'left', 'center')):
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
    fig.savefig(FIGURAS / 'koyna_secao.pdf')
    P, T = malha_barragem(16)
    F = np.column_stack([forcas_barragem(P, T, peso, h)
                         for h in (0, 91.75)])
    U = resolve_apoiado(monta_rigidez(P, T, C), F, 34)
    fig, ax = plt.subplots(1, 3, figsize=(5.8, 2.6), layout='constrained',
                           gridspec_kw=dict(width_ratios=[1, 1, 1.55]))
    for k, t in enumerate(('vazia', 'cheia')):
        Q = P + 1500 * U[:, k].reshape((-1, 2))
        ax[k].triplot(Q[:, 0], Q[:, 1], T, color='0.6', lw=0.25)
        ax[k].plot(*borda, 'k--', lw=0.8)
        ax[k].set_title(t, fontsize=9)
        ax[k].set_aspect('equal')
        ax[k].set_xlim(-16, 74)
        ax[k].set_ylim(-3, 106)
        ax[k].axis('off')
    for n, e in ((16, ':'), (32, '--'), (128, '-')):
        ax[2].plot(*base[n], 'k' + e, lw=1, label=f'$n={n}$')
    W, x = 93.054, 35.49
    r = [-W / 70 * (1 + d * 6 * (x - 35) / 70) for d in (-1, 1)]
    ax[2].plot([0, 70], r, color='0.55', lw=2, label='viga', zorder=0)
    ax[2].axhline(0, color='k', lw=0.5)
    ax[2].set_xlabel('$x$ (m)')
    ax[2].set_ylabel(r'$\sigma_y$ na base (MPa)')
    ax[2].spines[['top', 'right']].set_visible(False)
    ax[2].legend(frameon=False, fontsize=8)
    ax[2].yaxis.set_major_formatter(
        lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '\u2212'))
    fig.savefig(FIGURAS / 'koyna_resultados.pdf')
    plt.close('all')


SECOES = dict(hilbert=wilkinson_hilbert, condicao=condicao,
              indefinidas=indefinidas, lauchli=lauchli,
              sensibilidade=sensibilidade, atualizacao=atualizacao,
              tikhonov=restricoes_tikhonov, toeplitz=toeplitz_circulante,
              ajuste=ajuste, poisson=poisson_erro,
              preenchimento=preenchimento, ordenacoes=ordenacoes,
              rede=rede, imagem=imagem, pca=pca,
              restauracao=restauracao, pagerank=pagerank_exemplo,
              koyna=koyna)

if __name__ == '__main__':
    for secao in sys.argv[1:] or SECOES:
        print(f'\n--- {secao}: {SECOES[secao].__doc__}')
        SECOES[secao]()
