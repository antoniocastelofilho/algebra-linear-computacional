import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc


def petsc_solve(A, b):
    """Solves A x = b with PETSc; A is in the CSR format.
    Each process has a group of rows. The method, the
    tolerance and the preconditioner come from the command
    line.
    """
    M = PETSc.Mat().createAIJ(A.shape)
    M.setUp()
    i, f = M.getOwnershipRange() # rows of this process
    P = A[i:f]
    p = P.indptr.astype(PETSc.IntType)
    c = P.indices.astype(PETSc.IntType)
    M.setPreallocationCSR((p, c, P.data))
    M.assemble()
    x, r = M.createVecs()
    r.setArray(b[i:f])
    ksp = PETSc.KSP().create()
    ksp.setOperators(M)
    ksp.setFromOptions()       # reads -ksp_type, -pc_type
    ksp.solve(r, x)
    return x, ksp
