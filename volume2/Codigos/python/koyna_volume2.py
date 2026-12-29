"""Barragem de Koyna, Seção 8.6: refaz os números e as figuras.

Uso: python koyna_volume2.py [tabela] [agua] [sismos] [figuras]
"""
import sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from malha_barragem import malha_barragem
from monta_rigidez import monta_rigidez
from forcas_barragem import forcas_barragem
from resolve_apoiado import resolve_apoiado
from massa_malha import massa_malha
from inverte_desloca import inverte_desloca
from resposta_espectral import resposta_espectral
from tensoes_malha import tensoes_malha
from expm_pade import expm_pade

FIG = Path(__file__).parents[2] / 'Figuras'
Y, NU, RHO = 31027e3, 0.15, 2.643        # kN/m^2; t/m^3
C = Y / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0],
                                [0, 0, (1 - NU) / 2]])


def Sa(w, a=0.49 * 9.81):
    """Espectro da norma indiana para rocha, amortecimento de 5%."""
    t = 2 * np.pi / w
    return a * np.where(t < 0.1, 1 + 15 * t, np.where(t < 0.4, 2.5, 1 / t))


def modos(K, m, b, p=10):
    G = sp.diags_array(np.sqrt(m[b:])).tocsc()
    lam, X, npr = inverte_desloca(K[b:, b:], G, 0, p, 30)
    i = np.argsort(lam)
    return np.sqrt(lam[i]), X[:, i], npr


def caso(n):
    P, T = malha_barragem(n)
    b = 2 * (n + 1)
    K = monta_rigidez(P, T, C)
    m = massa_malha(P, T, RHO)
    w, X, npr = modos(K, m, b)
    r = np.zeros(len(m) - b)
    r[0::2] = 1
    D, gam = resposta_espectral(w, X, m[b:], r, Sa)
    U = resolve_apoiado(K, forcas_barragem(P, T, RHO * 9.81, 91.75)[:, None], b)
    D = np.vstack([np.zeros((b, D.shape[1])), D])
    S0 = tensoes_malha(P, T, C, U)[:, 1, 0] / 1000
    S = tensoes_malha(P, T, C, D)[:, 1] / 1000
    return dict(P=P, T=T, K=K, m=m, b=b, w=w, X=X, npr=npr, r=r, D=D,
                gam=gam, S0=S0, S=S, sis=np.hypot.reduce(S, axis=1))


def face(c, n, j):
    """Triângulos com um lado na face j (0 ou n), da base à crista."""
    k = np.flatnonzero((c['T'] % (n + 1) == j).sum(axis=1) == 2)
    y = c['P'][c['T'][k], 1].mean(axis=1)
    i = np.argsort(y)
    return k[i], y[i]


def tabela():
    for n in (8, 16, 32, 64):
        c = caso(n)
        mt = c['m'][c['b']::2].sum()
        ef = 100 * c['gam']**2 / mt
        print(f'n = {n}, N = {len(c["r"])}, {c["npr"]} sistemas, omega =',
              c['w'][:6].round(2))
        print('  massa (%)', ef.round(1), 'soma', ef.sum().round(1), 'crista (mm)',
              1000 * np.hypot.reduce(c['D'][-2 * (n + 1)]).round(4))
        for nome, j in (('montante', 0), ('jusante', n)):
            k, y = face(c, n, j)
            t = c['sis'][k] + c['S0'][k]
            i = np.argmax(np.where(y > 15, t, -99))
            print(f'  {nome}: pé {t[0]:.2f}; máximo {t[i]:.2f} em y = {y[i]:.1f}, '
                  f'sismo {c["sis"][k[i]]:.2f}, repouso {c["S0"][k[i]]:.2f}, modos',
                  abs(c['S'][k[i]]).round(2)[:4],
                  f'a_0 crítico = {0.49 * (2.9 - c["S0"][k[i]]) / c["sis"][k[i]]:.3f} g')


def agua():
    """Massa de água de Westergaard."""
    n = 32
    c = caso(n)
    P, m = c['P'], c['m'].copy()
    k = np.flatnonzero(P[:, 0] == 0)
    y = P[k, 1]
    L = np.gradient(y)
    L[[0, -1]] /= 2
    m[2 * k] += 0.875 * np.sqrt(91.75 * np.maximum(91.75 - y, 0)) * L
    print('sem água', c['w'][:4].round(2), 'com água', modos(c['K'], m, c['b'])[0][:4].round(2))


def sismos():
    """Superposição no tempo e raiz da soma dos quadrados."""
    n = 16
    c = caso(n)
    k, y = face(c, n, 0)
    i = k[np.argmax(np.where(y > 15, c['sis'][k] + c['S0'][k], -99))]
    s = c['S'][i] / Sa(c['w']) * c['w']**2     # tensão para z_j = gam_j
    dt = 0.002
    t = np.arange(0, 20, dt)
    env = np.minimum(t / 2, 1) * np.exp(-0.3 * np.maximum(t - 8, 0))
    f = np.linspace(2, 150, 400)
    q = []
    for sem in range(12):
        g = np.random.default_rng(sem)
        a = np.cos(np.outer(t, f) + 2 * np.pi * g.random(400))
        a = env * (a @ (1 / np.sqrt(1 + (f / 40)**4)))
        a *= 0.49 * 9.81 / abs(a).max()
        Z = np.zeros((10, len(t)))
        for j, w in enumerate(c['w']):
            A = np.array([[0, 1], [-w**2, -0.1 * w]])
            E = expm_pade(dt * A)
            v = np.linalg.solve(A, (E - np.eye(2)) @ [0, -1])
            z = np.zeros(2)
            for l in range(len(t) - 1):
                z = E @ z + v * (a[l] + a[l + 1]) / 2
                Z[j, l + 1] = z[0]
        q.append(abs(s @ Z).max() / np.hypot.reduce(s * abs(Z).max(axis=1)))
    print('exato / estimativa:', np.round(q, 2), 'média', np.mean(q).round(2))


def virgula(v, _=None):
    return f'{v:g}'.replace('.', ',').replace('-', '\u2212')


def figuras():
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9,
                         'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})
    c64, c = caso(64), caso(16)
    borda = np.array([[0, 0], [70, 0], [19.25, 66.5], [14.8, 103], [0, 103], [0, 0]]).T
    fig, axs = plt.subplots(1, 4, figsize=(5.9, 2.4), layout='constrained')
    for j, ax in enumerate(axs):
        x = np.append(np.zeros(c['b']), c['X'][:, j])
        x *= np.sign(x[-2]) if j != 2 else np.sign(x[-1])
        Q = c['P'] + 14 * (x / abs(x).max()).reshape((-1, 2))
        ax.triplot(Q[:, 0], Q[:, 1], c['T'], color='0.55', lw=0.25)
        ax.plot(*borda, 'k--', lw=0.8)
        om = f'{c64["w"][j]:.1f}'.replace('.', '{,}')
        ax.set_title(rf'$\omega_{j+1}={om}$', fontsize=9)
        ax.set_aspect('equal')
        ax.set_xlim(-16, 82)
        ax.set_ylim(-3, 119)
        ax.axis('off')
    fig.savefig(FIG / 'koyna_modos.pdf')
    c = c64
    fig, ax = plt.subplots(1, 3, figsize=(5.9, 2.7), layout='constrained',
                           gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    t = np.linspace(0.001, 1, 500)
    ax[0].plot(t, Sa(2 * np.pi / t) / 9.81, 'k', lw=1.2)
    T = 2 * np.pi / c['w'][:4]
    ax[0].plot(T, Sa(c['w'][:4]) / 9.81, 'ko', ms=4)
    for j in range(4):
        ax[0].text(T[j] + (0 if j < 2 else -0.02), Sa(c['w'][j]) / 9.81 + 0.03, str(j + 1),
                   ha='center' if j < 2 else 'right', va='bottom', fontsize=8)
    ax[0].set(xlabel='$T=2\\pi/\\omega$ (s)', ylabel='$S_a/g$', ylim=(0, 1.45), xlim=(0, 1))
    for a, j, nome in ((ax[1], 0, 'montante'), (ax[2], 64, 'jusante')):
        k, y = face(c, 64, j)
        a.axhspan(66.5 - 1, 66.5 + 1, color='0.85', lw=0)
        a.axvline(2.9, color='0.4', lw=0.9, ls=':')
        a.plot(c['S0'][k], y, 'k--', lw=0.9, label='repouso')
        a.plot((c['S0'] + c['sis'])[k], y, 'k', lw=1.2, label='terremoto')
        a.set(xlabel=r'$\sigma_y$ (MPa)', title='face de ' + nome, ylim=(0, 103), xlim=(-4, 15))
        a.title.set_fontsize(9)
    ax[1].set_ylabel('$y$ (m)')
    ax[2].legend(frameon=False, fontsize=7.5, loc='lower right')
    for a in ax:
        a.spines[['top', 'right']].set_visible(False)
        a.xaxis.set_major_formatter(virgula)
        a.yaxis.set_major_formatter(virgula)
    fig.savefig(FIG / 'koyna_terremoto.pdf')


if __name__ == '__main__':
    for nome in sys.argv[1:] or ('tabela', 'agua', 'sismos', 'figuras'):
        print('---', nome)
        globals()[nome]()
