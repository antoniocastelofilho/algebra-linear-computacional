import sys
import petsc4py
petsc4py.init(sys.argv)
from petsc4py import PETSc


def block_solve(A, b, R, block=3):
    """Solves A x = b with PETSc. The matrix has three
    unknowns per point, and the columns of R are the
    vectors that multigrid must preserve.
    """
    comm, n = PETSc.COMM_WORLD, len(b)//3
    i = 3*(n*comm.rank//comm.size)   # whole points only
    f = 3*(n*(comm.rank + 1)//comm.size)
    S = A[i:f]
    p = S.indptr.astype(PETSc.IntType)
    c = S.indices.astype(PETSc.IntType)
    t = (f - i, 3*n)
    M = PETSc.Mat().createAIJ((t, t), block,
                              csr=(p, c, S.data))
    V = PETSc.Vec
    v = [V().createWithArray(r[i:f].copy(), t, block)
         for r in R.T]
    if v:
        N = PETSc.NullSpace().create(vectors=v)
        M.setNearNullSpace(N)
    x, r = M.createVecs()
    r.setArray(b[i:f])
    ksp = PETSc.KSP().create()
    ksp.setOperators(M)
    ksp.setType("cg")
    ksp.setNormType(ksp.NormType.UNPRECONDITIONED)
    ksp.setFromOptions()
    ksp.solve(r, x)
    return x, ksp
