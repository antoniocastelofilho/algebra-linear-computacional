"""Reproduces the numbers of SLEPc in Chapter 7. Usage, for example:
python3 chap7_slepc.py -st_pc_factor_mat_solver_type mumps"""
from slepc_eigenvalues import slepc_eigenvalues, PETSc
from slepc_slice import slepc_slice
from cube_mesh import cube_mesh
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
clock = PETSc.Log.getTime
A = cube_mesh((100, 100)); B = sp.csr_array(sp.block_diag([A]*3))
t = clock(); w = np.sort(slepc_eigenvalues(B, 4)); print("three copies:", w, f"{clock() - t:.2f} s")
t = clock(); w = np.sort(slepc_slice(B, 0., .006)); print("three copies, interval:", w, f"{clock() - t:.2f} s")
t = clock(); w = np.sort(eigsh(sp.csc_array(B), 4, sigma=0)[0]); print("three copies, ARPACK:", w, f"{clock() - t:.2f} s")
A = cube_mesh((30,)*3); l = 2 - 2*np.cos(np.pi*np.arange(1, 31)/31)
e = np.sort((l[:, None, None] + l[:, None] + l).ravel())
t = clock(); w = np.sort(slepc_eigenvalues(A, 6)); print("cube 30:", len(w), w[:6], abs(w[:6]-e[:6]).max(), f"{clock() - t:.2f} s")
t = clock(); w = np.sort(slepc_slice(A, 0., .4)); print("cube 30, interval:", len(w), (e < .4).sum(), f"{clock() - t:.2f} s")
t = clock(); w = np.sort(eigsh(sp.csc_array(A), 6, sigma=0)[0]); print("cube 30, ARPACK:", w, f"{clock() - t:.2f} s")
