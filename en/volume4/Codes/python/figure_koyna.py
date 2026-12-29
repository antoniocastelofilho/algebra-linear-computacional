"""Figure of Chapter 9: mesh with n = 7 and the first two modes."""
from koyna_problem import problem
from mesh_3d import mesh_3d
import numpy as np
import scipy.sparse.linalg as ssl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

A, b, Q, c, w, M = problem(7, mass=True)
P, H, r = mesh_3d(7, 100.)
l, X = ssl.eigsh(((A + A.T)/2).tocsc(), 2, M.tocsc(), sigma=0.)
free = ~((P[:, 2] <= -70 + 1e-6) | (P[:, 0] <= -70 + 1e-6) | (P[:, 0] >= 140 - 1e-6))
F = H[:, [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]].reshape(-1, 4)
_, i, k = np.unique(np.sort(F, 1), axis=0, return_index=True, return_counts=True)
i = i[k == 1]; F, rock = F[i], np.repeat(r, 6)[i]
fig = plt.figure(figsize=(7.2, 2.7))
for j in range(3):
    D = np.zeros_like(P)
    if j: v = X[:, j - 1].reshape(-1, 3); D[free] = 22*v/abs(v).max()
    ax = fig.add_subplot(1, 3, j + 1, projection="3d")
    ax.add_collection3d(Poly3DCollection((P + D)[F], facecolors=np.where(rock[:, None], [[.80, .80, .80]], [[.96, .96, .96]]), edgecolors="k", linewidths=.25))
    ax.set(xlim=(-70, 140), ylim=(-55, 155), zlim=(-70, 140)); ax.set_box_aspect((1, 1, 1), zoom=1.25); ax.view_init(22, -58); ax.set_axis_off()
fig.subplots_adjust(0, .02, 1, 1, 0, 0); fig.savefig("../../Figures/koyna_3d.pdf")
