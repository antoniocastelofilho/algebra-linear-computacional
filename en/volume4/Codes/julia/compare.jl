# The same four problems of chap3_4_examples.py, part 4d, and the substitution of part 4c.
using LinearAlgebra, Random, Printf
Random.seed!(0)
function subst(U, b)
    x = copy(b)
    for i in length(b):-1:1
        for j in i+1:length(b)
            x[i] -= U[i, j] * x[j]
        end
        x[i] /= U[i, i]
    end
    return x
end
function subst_col(U, b)
    x = copy(b)
    for j in length(b):-1:1
        x[j] /= U[j, j]
        @inbounds @simd for i in 1:j-1
            x[i] -= U[i, j] * x[j]
        end
    end
    return x
end
best_time(f, k) = (f(); minimum(@elapsed(f()) for _ in 1:k))
BLAS.set_num_threads(4)
A = randn(4000, 4000); b = A[:, 1]; S = Symmetric(A[1:1500, 1:1500]); C = A[1:1000, 1:1000]
@printf("solve4000 %.3f eigh1500 %.3f svd1000 %.3f AB %.3f threads %d\n", best_time(() -> A \ b, 3), best_time(() -> eigen(S), 3), best_time(() -> svd(C), 3), best_time(() -> A * A, 3), BLAS.get_num_threads())
U = triu(randn(2000, 2000)) + 60I; c = randn(2000)
@printf("subst rows %.1e columns %.1e library %.1e\n", best_time(() -> subst(U, c), 10), best_time(() -> subst_col(U, c), 10), best_time(() -> UpperTriangular(U) \ c, 10))
