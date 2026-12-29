"""Gera as figuras numéricas do volume 2 (NumPy, SciPy e Matplotlib)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9})
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Figuras')


def pseudo():
    """Autovalores perturbados e pseudoespectro da matriz W_20 (Capítulo 2)."""
    n = 20
    W = np.diag(np.arange(n, 0, -1.0)) + n*np.diag(np.ones(n-1), 1)
    x, y = np.linspace(-6, 27, 199), np.linspace(-11, 11, 133)
    Z = np.array([[np.linalg.svd((a+1j*b)*np.eye(n)-W, compute_uv=False)[-1]
                   for a in x] for b in y])
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    cs = ax.contour(x, y, np.log10(np.maximum(Z, 1e-300)), levels=[-10, -8, -6, -4], colors='0.45',
                    linewidths=.8, linestyles='solid')
    ax.clabel(cs, fmt=lambda v: '$10^{%d}$' % v, fontsize=7)
    for _ in range(30):
        E = rng.standard_normal((n, n))
        e = np.linalg.eigvals(W + 1e-10*E/np.linalg.norm(E, 2))
        ax.plot(e.real, e.imag, '.', color='tab:blue', ms=2)
    ax.plot(np.arange(1, n+1), np.zeros(n), 'k+', ms=6)
    ax.set_aspect('equal')
    ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_xlabel('parte real')
    ax.set_ylabel('parte imaginária')
    fig.savefig(os.path.join(FIG, 'pseudoespectro.pdf'), bbox_inches='tight')
    plt.close(fig)


def predio():
    """Modos de vibração de um prédio de cinco andares (Capítulo 8)."""
    n = 5
    K = 2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    K[-1, -1] = 1
    w2, X = np.linalg.eigh(K)
    fig, axs = plt.subplots(1, n, figsize=(5.2, 1.9), sharey=True)
    for j, ax in enumerate(axs):
        x = np.r_[0, X[:, j]*np.sign(X[-1, j])]
        ax.axvline(0, color='0.75', lw=.8, ls='--')
        ax.plot(x, range(n+1), '-', color='0.3', lw=1)
        ax.plot(x[1:], range(1, n+1), 's', color='tab:blue', ms=5)
        ax.plot(0, 0, 'k_', ms=16)
        ax.set_xlim(-.9, .9)
        ax.axis('off')
        ax.set_title(r'$\omega_%d=%s$' % (j+1, ('%.3f' % np.sqrt(w2[j])).replace('.', '{,}')),
                     fontsize=9)
    fig.savefig(os.path.join(FIG, 'modos_predio.pdf'), bbox_inches='tight')
    plt.close(fig)


def membrana():
    """Primeiros modos da membrana em L (Capítulo 8)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    N = 60
    M = np.zeros((2*N+1, 2*N+1), bool)
    M[1:-1, 1:-1] = True
    M[N:, N:] = False
    num = -np.ones(M.shape, int)
    num[M] = np.arange(M.sum())
    p = np.r_[num[:-1].ravel(), num[:, :-1].ravel()]
    q = np.r_[num[1:].ravel(), num[:, 1:].ravel()]
    k = (p >= 0) & (q >= 0)
    n = M.sum()
    W = sp.coo_matrix((np.ones(k.sum()), (p[k], q[k])), (n, n))
    A = ((4*sp.eye(n) - W - W.T)*N**2).tocsc()
    lam, X = eigsh(A, 4, sigma=0, v0=np.ones(n))
    fig, axs = plt.subplots(1, 4, figsize=(5.6, 1.6))
    t = np.linspace(0, 2, 2*N+1)
    for j, ax in enumerate(axs):
        U = np.full(M.shape, np.nan)
        U[:] = 0
        U[M] = X[:, j]/np.abs(X[:, j]).max()
        if U.sum() < 0:
            U = -U
        U[N+1:, N+1:] = np.nan
        ax.contourf(t, t, U, levels=np.linspace(-1, 1, 21), cmap='RdBu_r')
        ax.contour(t, t, U, levels=[-.75, -.5, -.25, .25, .5, .75], colors='k', linewidths=.3)
        ax.plot([0, 2, 2, 1, 1, 0, 0], [0, 0, 1, 1, 2, 2, 0], 'k', lw=.9)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(r'$\lambda_%d\approx%s$' % (j+1, ('%.2f' % lam[j]).replace('.', '{,}')), fontsize=9)
    fig.savefig(os.path.join(FIG, 'membrana_L.pdf'), bbox_inches='tight')
    plt.close(fig)


def carate():
    """Grafo do clube de caratê, dividido pelo vetor de Fiedler (Capítulo 8)."""
    arq = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'karate.txt')
    A = np.loadtxt(arq, int) - 1
    W = np.zeros((34, 34))
    W[A[:, 0], A[:, 1]] = W[A[:, 1], A[:, 0]] = 1
    d = W.sum(0)
    _, X = np.linalg.eigh(np.diag(d) - W)
    v = X[:, 1]*np.sign(X[33, 1])
    # posições: distâncias no plano próximas das distâncias no grafo (SMACOF)
    D = np.where(W > 0, 1.0, np.inf)
    np.fill_diagonal(D, 0)
    for k in range(34):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    Z = 5*X[:, 1:3]*np.sign(X[33, 1:3])
    P = np.where(D > 0, 1/np.maximum(D, 1)**2, 0)
    V = np.linalg.pinv(np.diag(P.sum(1)) - P)
    for _ in range(300):
        r = np.linalg.norm(Z[:, None] - Z[None], axis=2)
        B = -P*D/np.where(r > 0, r, 1)
        np.fill_diagonal(B, 0)
        np.fill_diagonal(B, -B.sum(1))
        Z = V @ B @ Z
    x, y = Z.T
    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for i, j in A:
        corte = v[i]*v[j] < 0
        ax.plot(x[[i, j]], y[[i, j]], '-', color='tab:red' if corte else '0.8',
                lw=1 if corte else .6, zorder=1)
    for s, c in ((v < 0, 'tab:blue'), (v > 0, 'tab:orange')):
        ax.scatter(x[s], y[s], s=85, color=c, edgecolors='k', linewidths=.4, zorder=2)
    for i in range(34):
        ax.text(x[i], y[i], str(i+1), ha='center', va='center', fontsize=6, zorder=3)
    ax.axis('off')
    fig.savefig(os.path.join(FIG, 'carate.pdf'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    pseudo()
    predio()
    membrana()
    carate()
