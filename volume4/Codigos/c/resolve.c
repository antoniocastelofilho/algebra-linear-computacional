#include <stdio.h>
#include <lapacke.h>

int main(void)
{
    double A[9] = {4, 1, 0,
                   1, 4, 1,
                   0, 1, 4};      /* por linhas */
    double b[3] = {5, 6, 5};
    lapack_int p[3];
    int info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, 3, 1,
                             A, 3, p, b, 1);
    if (info != 0) return 1;
    printf("%g %g %g\n", b[0], b[1], b[2]);
    return 0;
}
