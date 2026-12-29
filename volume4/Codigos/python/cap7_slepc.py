"""Reproduz os números da SLEPc no capítulo 7. Uso, por exemplo:
python3 cap7_slepc.py -st_pc_factor_mat_solver_type mumps"""
from autoval_slepc import autoval_slepc, PETSc
from fatia_slepc import fatia_slepc
from malha_cubo import malha_cubo
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
rel = PETSc.Log.getTime
A = malha_cubo((100, 100)); B = sp.csr_array(sp.block_diag([A]*3))
t = rel(); w = np.sort(autoval_slepc(B, 4)); print("três cópias:", w, f"{rel() - t:.2f} s")
t = rel(); w = np.sort(fatia_slepc(B, 0., .006)); print("três cópias, intervalo:", w, f"{rel() - t:.2f} s")
t = rel(); w = np.sort(eigsh(sp.csc_array(B), 4, sigma=0)[0]); print("três cópias, ARPACK:", w, f"{rel() - t:.2f} s")
A = malha_cubo((30,)*3); l = 2 - 2*np.cos(np.pi*np.arange(1, 31)/31)
e = np.sort((l[:, None, None] + l[:, None] + l).ravel())
t = rel(); w = np.sort(autoval_slepc(A, 6)); print("cubo 30:", len(w), w[:6], abs(w[:6]-e[:6]).max(), f"{rel() - t:.2f} s")
t = rel(); w = np.sort(fatia_slepc(A, 0., .4)); print("cubo 30, intervalo:", len(w), (e < .4).sum(), f"{rel() - t:.2f} s")
t = rel(); w = np.sort(eigsh(sp.csc_array(A), 6, sigma=0)[0]); print("cubo 30, ARPACK:", w, f"{rel() - t:.2f} s")
