# Os mesmos quatro problemas do cap3_4_exemplos.py, parte 4d, e a substituição da parte 4c.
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
mede(f, k) = (f(); minimum(@elapsed(f()) for _ in 1:k))
BLAS.set_num_threads(4)
A = randn(4000, 4000); b = A[:, 1]; S = Symmetric(A[1:1500, 1:1500]); C = A[1:1000, 1:1000]
@printf("solve4000 %.3f eigh1500 %.3f svd1000 %.3f AB %.3f threads %d\n", mede(() -> A \ b, 3), mede(() -> eigen(S), 3), mede(() -> svd(C), 3), mede(() -> A * A, 3), BLAS.get_num_threads())
U = triu(randn(2000, 2000)) + 60I; c = randn(2000)
@printf("subst linhas %.1e colunas %.1e biblioteca %.1e\n", mede(() -> subst(U, c), 10), mede(() -> subst_col(U, c), 10), mede(() -> UpperTriangular(U) \ c, 10))
