import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc


def resolve_petsc(A, b):
    """Resolve A x = b com a PETSc; A está no formato CSR.
    Cada processo tem um grupo de linhas. O método, a
    tolerância e o precondicionador vêm da linha de
    comando.
    """
    M = PETSc.Mat().createAIJ(A.shape)
    M.setUp()
    i, f = M.getOwnershipRange() # linhas deste processo
    P = A[i:f]
    p = P.indptr.astype(PETSc.IntType)
    c = P.indices.astype(PETSc.IntType)
    M.setPreallocationCSR((p, c, P.data))
    M.assemble()
    x, r = M.createVecs()
    r.setArray(b[i:f])
    ksp = PETSc.KSP().create()
    ksp.setOperators(M)
    ksp.setFromOptions()         # lê -ksp_type, -pc_type
    ksp.solve(r, x)
    return x, ksp
