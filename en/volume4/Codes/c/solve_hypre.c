/* Poisson on the cube, with m^3 points: conjugate gradients
   with BoomerAMG, the algebraic multigrid of hypre. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <HYPRE.h>
#include <HYPRE_krylov.h>
#include <HYPRE_parcsr_ls.h>

int main(int argc, char **argv)
{
    int p, np, m = argc > 1 ? atoi(argv[1]) : 50, steps;
    double res;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &p);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    HYPRE_Initialize();

    /* rows of this process: from i0 to i1 */
    int n = m * m * m;
    int i0 = (long)n * p / np, i1 = (long)n * (p + 1) / np - 1;
    HYPRE_IJMatrix A;
    HYPRE_IJVector b, x;
    HYPRE_IJMatrixCreate(MPI_COMM_WORLD, i0, i1, i0, i1, &A);
    HYPRE_IJMatrixSetObjectType(A, HYPRE_PARCSR);
    HYPRE_IJMatrixInitialize(A);
    HYPRE_IJVectorCreate(MPI_COMM_WORLD, i0, i1, &b);
    HYPRE_IJVectorSetObjectType(b, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize(b);
    HYPRE_IJVectorCreate(MPI_COMM_WORLD, i0, i1, &x);
    HYPRE_IJVectorSetObjectType(x, HYPRE_PARCSR);
    HYPRE_IJVectorInitialize(x);

    for (int l = i0; l <= i1; l++) {
        int i = l % m, j = l / m % m, k = l / m / m, nc = 0;
        int c[7];
        double v[7], one = 1, zero = 0;
        c[nc] = l; v[nc++] = 6;
        if (i > 0)     { c[nc] = l - 1;     v[nc++] = -1; }
        if (i < m - 1) { c[nc] = l + 1;     v[nc++] = -1; }
        if (j > 0)     { c[nc] = l - m;     v[nc++] = -1; }
        if (j < m - 1) { c[nc] = l + m;     v[nc++] = -1; }
        if (k > 0)     { c[nc] = l - m * m; v[nc++] = -1; }
        if (k < m - 1) { c[nc] = l + m * m; v[nc++] = -1; }
        HYPRE_IJMatrixSetValues(A, 1, &nc, &l, c, v);
        HYPRE_IJVectorSetValues(b, 1, &l, &one);
        HYPRE_IJVectorSetValues(x, 1, &l, &zero);
    }
    HYPRE_IJMatrixAssemble(A);
    HYPRE_IJVectorAssemble(b);
    HYPRE_IJVectorAssemble(x);
    HYPRE_ParCSRMatrix pA;
    HYPRE_ParVector pb, px;
    HYPRE_IJMatrixGetObject(A, (void **)&pA);
    HYPRE_IJVectorGetObject(b, (void **)&pb);
    HYPRE_IJVectorGetObject(x, (void **)&px);

    double t = MPI_Wtime();
    /* start of the excerpt in the book */
    HYPRE_Solver cg, amg;
    HYPRE_BoomerAMGCreate(&amg);
    HYPRE_BoomerAMGSetMaxIter(amg, 1); /* one V-cycle */
    HYPRE_BoomerAMGSetTol(amg, 0.0);
    HYPRE_BoomerAMGSetStrongThreshold(amg, 0.5);

    HYPRE_ParCSRPCGCreate(MPI_COMM_WORLD, &cg);
    HYPRE_PCGSetTwoNorm(cg, 1);
    HYPRE_PCGSetTol(cg, 1e-8);
    HYPRE_PCGSetMaxIter(cg, 200);
    HYPRE_PCGSetPrecond(cg,
        (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSolve,
        (HYPRE_PtrToSolverFcn)HYPRE_BoomerAMGSetup, amg);
    HYPRE_ParCSRPCGSetup(cg, pA, pb, px);
    HYPRE_ParCSRPCGSolve(cg, pA, pb, px);
    HYPRE_PCGGetNumIterations(cg, &steps);
    HYPRE_PCGGetFinalRelativeResidualNorm(cg, &res);
    /* end of the excerpt in the book */
    t = MPI_Wtime() - t;

    double bb, rr;                /* residual, computed again */
    HYPRE_ParVectorInnerProd(pb, pb, &bb);
    HYPRE_ParCSRMatrixMatvec(-1.0, pA, px, 1.0, pb);
    HYPRE_ParVectorInnerProd(pb, pb, &rr);
    if (p == 0)
        printf("hypre: m = %d, processes %d, steps %d, "
               "residual %.1e, time %.2f s\n",
               m, np, steps, sqrt(rr / bb), t);
    HYPRE_ParCSRPCGDestroy(cg);
    HYPRE_BoomerAMGDestroy(amg);
    HYPRE_IJMatrixDestroy(A);
    HYPRE_IJVectorDestroy(b);
    HYPRE_IJVectorDestroy(x);
    HYPRE_Finalize();
    MPI_Finalize();
    return 0;
}
