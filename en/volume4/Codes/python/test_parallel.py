"""Tests of the codes of Chapters 7 and 8 that use MPI.
Usage: mpiexec -n 4 python3 test_parallel.py"""
from petsc_solve import petsc_solve, PETSc
from slepc_eigenvalues import slepc_eigenvalues
from slepc_slice import slepc_slice
from parallel_cg import parallel_cg
from cube_mesh import cube_mesh
from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD; m = 12
A = cube_mesh((m,)*3); b = np.random.default_rng(1).random(m**3)
PETSc.Options().setValue("ksp_rtol", 1e-12)
x, ksp = petsc_solve(A, b)
y = np.concatenate(comm.allgather(x.getArray()))
assert np.linalg.norm(A @ y - b) < 1e-8*np.linalg.norm(b)

c = np.zeros((m//comm.size + 2, m, m)); i = comm.rank*(m//comm.size)
c[1:-1] = b.reshape(m, m, m)[i:i + m//comm.size]
z, k = parallel_cg(c, 1e-12)
z = np.concatenate(comm.allgather(z[1:-1].copy())).ravel()
assert np.linalg.norm(z - y) < 1e-8*np.linalg.norm(y)

z, k = parallel_cg(0*c); assert k == 0 and abs(z).max() == 0   # b = 0

from block_solve import block_solve
from rigid_motions import rigid_motions
from koyna_problem import problem

A, b, P, c, weight = problem(4, 35.)
R = rigid_motions(P); assert abs(R.T @ R - np.eye(6)).max() < 1e-12
op = PETSc.Options(); op["pc_type"] = "gamg"; steps = []
for V in (R[:, :0], R):
    x, ksp = block_solve(A, b, V); steps.append(ksp.its)
    y = np.concatenate(comm.allgather(x.getArray()))
    assert np.linalg.norm(A @ y - b) < 1e-10*np.linalg.norm(b)
assert steps[1] < steps[0]
op.delValue("pc_type")

A = cube_mesh((m,)*3)
if comm.size == 1:        # the two from SLEPc use the decomposition on one process
    l = np.linalg.eigvalsh(A.toarray())
    for s in slepc_eigenvalues(A, 4):          # some repeated one may be missing
        assert abs(l - s).min() < 1e-7
    w = np.sort(slepc_slice(A, 0., 1.))
    assert len(w) == (l < 1).sum() and abs(w - l[:len(w)]).max() < 1e-7
if comm.rank == 0:
    print("test_parallel: ok,", comm.size, "processes")
