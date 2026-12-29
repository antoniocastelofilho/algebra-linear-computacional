"""Measurements of the Koyna dam, Chapter 9.
Usage: mpiexec -n 4 python3 chap9_koyna.py -n 14
[-rot 0|3|6] [-block 1] [PETSc options]"""
from block_solve import block_solve, PETSc
from koyna_problem import problem
from rigid_motions import rigid_motions
import numpy as np

op, clock = PETSc.Options(), PETSc.Log.getTime
A, b, P, c, weight = problem(op.getInt("n", 7))
R = rigid_motions(P)[:, :op.getInt("rot", 6)]
if not op.hasName("ksp_rtol"):
    op["ksp_rtol"] = 1e-8
t = clock()
x, ksp = block_solve(A, b, R, op.getInt("block", 3))
t = clock() - t
M, _ = ksp.getOperators()
r = M.createVecLeft()
r.setArray(b[slice(*M.getOwnershipRange())])
nb = r.norm()
r.axpy(-1, M @ x)
i, f = x.getOwnershipRange()
u = x.comm.tompi4py().allreduce(x[c] if i <= c < f else 0.)
PETSc.Sys.Print(f"{len(b)} unknowns, {ksp.its} steps, "
                f"{t:.2f} s, residual {r.norm()/nb:.0e}, "
                f"crest {1e3*u:.4f} mm")
