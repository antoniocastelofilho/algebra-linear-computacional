import numpy as np


def malha_cilindro(n):
    """Canal de 2,2 m por 0,41 m com um cilindro de raio
    0,05 e centro (0,2, 0,2). Um anel de 4n x n quadriláteros
    vai do cilindro ao quadrado de lado 0,41, e uma malha
    regular cobre o resto. Cada quadrilátero vira dois
    triângulos. Devolve pontos P e vértices T."""
    H, c = 0.41, np.array([0.2, 0.2])
    s = np.linspace(0, H, n + 1)[:-1]
    z = 0 * s
    Q = np.concatenate([np.column_stack(v) for v in
            [(s, z), (z + H, s), (H - s, z + H), (z, H - s)]])
    d = Q - c
    C = c + 0.05 * d / np.linalg.norm(d, axis=1)[:, None]
    t = np.linspace(0, 1, n + 1) ** 1.6  # finos no cilindro
    P = [C + (Q - C) * a for a in t]
    m = round(0.8 * (2.2 - H) / H * n)
    x, y = np.meshgrid(np.linspace(H, 2.2, m + 1),
                       np.linspace(0, H, n + 1), indexing="ij")
    P.append(np.column_stack([x.ravel(), y.ravel()]))
    i, j = np.divmod(np.arange(4 * n * n), 4 * n)
    a, b = 4*n*i + j, 4*n*i + (j + 1) % (4*n)
    e, f = a + 4*n, b + 4*n
    T = [np.column_stack(v) for v in [(a, f, b), (a, e, f)]]
    a = np.arange(m * (n + 1))
    a = a[a % (n + 1) < n] + 4 * n * (n + 1)
    T += [np.column_stack([a, a + n + 1, a + n + 2]),
          np.column_stack([a, a + n + 2, a + 1])]
    P, T = np.round(np.concatenate(P), 12), np.concatenate(T)
    P, i = np.unique(P, axis=0, return_inverse=True)
    return P, i.ravel()[T]
