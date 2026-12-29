# Index of the codes

Generated from the chapters. The number is that of the List of Codes of each volume, the same in both editions.
The last column points to the file of the Portuguese edition.

## Volume 1: Special Matrices and Matrix Decompositions

### Printed in the book

| Code | Description | File | Portuguese |
|---|---|---|---|
| 2.1 | Gauss transformation that zeros column $k$ of $A$ below the diagonal | [gauss_transform.py](volume1/Codes/python/gauss_transform.py) | [mat_gauss.py](../volume1/Codigos/python/mat_gauss.py) |
| 2.2 | Householder vector that takes $x$ to a multiple of $e_1$ | [householder.py](volume1/Codes/python/householder.py) | [householder.py](../volume1/Codigos/python/householder.py) |
| 2.3 | Parameters of the Givens rotation that zeros $x_j$ using $x_i$ | [rot_givens.py](volume1/Codes/python/rot_givens.py) | [rot_givens.py](../volume1/Codigos/python/rot_givens.py) |
| 3.1 | Decomposition $A=LU$ without pivoting, overwriting a copy of $A$ | [simple_lu.py](volume1/Codes/python/simple_lu.py) | [lu_simples.py](../volume1/Codigos/python/lu_simples.py) |
| 3.2 | Decomposition $PA=LU$ with partial pivoting | [lu_pivot.py](volume1/Codes/python/lu_pivot.py) | [lu_pivo.py](../volume1/Codigos/python/lu_pivo.py) |
| 3.3 | Cholesky factor $G$, with $A=GG^T$ | [simple_cholesky.py](volume1/Codes/python/simple_cholesky.py) | [cholesky_simples.py](../volume1/Codigos/python/cholesky_simples.py) |
| 3.4 | $QR$ decomposition by Householder reflections | [qr_householder.py](volume1/Codes/python/qr_householder.py) | [qr_householder.py](../volume1/Codigos/python/qr_householder.py) |
| 3.5 | $QR$ decomposition by Givens rotations | [qr_givens.py](volume1/Codes/python/qr_givens.py) | [qr_givens.py](../volume1/Codigos/python/qr_givens.py) |
| 4.1 | Column-oriented forward substitution | [forward_subst.py](volume1/Codes/python/forward_subst.py) | [subst_progressiva.py](../volume1/Codigos/python/subst_progressiva.py) |
| 4.2 | Column-oriented back substitution | [back_subst.py](volume1/Codes/python/back_subst.py) | [subst_regressiva.py](../volume1/Codigos/python/subst_regressiva.py) |
| 4.3 | Solution of $Ax=b$ by $PA=LU$ | [solve_plu.py](volume1/Codes/python/solve_plu.py) | [resolve_plu.py](../volume1/Codigos/python/resolve_plu.py) |
| 4.4 | Iterative refinement with the factors of $PA=LU$ | [refinement.py](volume1/Codes/python/refinement.py) | [refinamento.py](../volume1/Codigos/python/refinamento.py) |
| 4.5 | Row equilibration with powers of $2$ | [equilibrate.py](volume1/Codes/python/equilibrate.py) | [equilibra.py](../volume1/Codigos/python/equilibra.py) |
| 4.6 | Estimate of $\kappa_1(A)$ from $PA=LU$ | [estimate_cond1.py](volume1/Codes/python/estimate_cond1.py) | [estima_cond1.py](../volume1/Codigos/python/estima_cond1.py) |
| 4.7 | Solution of $(A+uv^T)x=b$ by the Sherman-Morrison formula | [sherman_morrison.py](volume1/Codes/python/sherman_morrison.py) | [sherman_morrison.py](../volume1/Codigos/python/sherman_morrison.py) |
| 4.8 | Decomposition $PAP^T=LDL^T$ with the Bunch-Kaufman strategy | [ldlt_bk.py](volume1/Codes/python/ldlt_bk.py) | [ldlt_bk.py](../volume1/Codigos/python/ldlt_bk.py) |
| 4.9 | Solution of $Ax=b$ by $PAP^T=LDL^T$ | [solve_ldlt.py](volume1/Codes/python/solve_ldlt.py) | [resolve_ldlt.py](../volume1/Codigos/python/resolve_ldlt.py) |
| 4.10 | Least squares by Householder, without forming $Q$ | [ls_householder.py](volume1/Codes/python/ls_householder.py) | [mq_householder.py](../volume1/Codigos/python/mq_householder.py) |
| 4.11 | Classical and modified Gram-Schmidt | [gram_schmidt.py](volume1/Codes/python/gram_schmidt.py) | [gram_schmidt.py](../volume1/Codigos/python/gram_schmidt.py) |
| 4.12 | Rank-$1$ update of the $QR$ decomposition | [qr_rank1.py](volume1/Codes/python/qr_rank1.py) | [qr_posto1.py](../volume1/Codigos/python/qr_posto1.py) |
| 4.13 | Cholesky factor of $A+xx^T$ | [chol_update.py](volume1/Codes/python/chol_update.py) | [chol_soma.py](../volume1/Codigos/python/chol_soma.py) |
| 4.14 | Cholesky factor of $A-xx^T$ | [chol_downdate.py](volume1/Codes/python/chol_downdate.py) | [chol_subtrai.py](../volume1/Codigos/python/chol_subtrai.py) |
| 4.15 | Minimum norm solution of a system with $m\le n$ | [minimum_norm.py](volume1/Codes/python/minimum_norm.py) | [norma_minima.py](../volume1/Codigos/python/norma_minima.py) |
| 4.16 | $QR$ decomposition with column pivoting | [qr_column_pivoting.py](volume1/Codes/python/qr_column_pivoting.py) | [qr_pivo_colunas.py](../volume1/Codigos/python/qr_pivo_colunas.py) |
| 4.17 | Least squares with equality constraints | [constrained_ls.py](volume1/Codes/python/constrained_ls.py) | [mq_restricoes.py](../volume1/Codigos/python/mq_restricoes.py) |
| 4.18 | Tikhonov regularization by least squares | [tikhonov.py](volume1/Codes/python/tikhonov.py) | [tikhonov.py](../volume1/Codigos/python/tikhonov.py) |
| 4.19 | Thomas algorithm for tridiagonal systems | [thomas.py](volume1/Codes/python/thomas.py) | [thomas.py](../volume1/Codigos/python/thomas.py) |
| 4.20 | Fast Fourier transform, with $n$ a power of $2$ | [recursive_fft.py](volume1/Codes/python/recursive_fft.py) | [fft_recursiva.py](../volume1/Codigos/python/fft_recursiva.py) |
| 4.21 | Circulant system by three transforms | [solve_circulant.py](volume1/Codes/python/solve_circulant.py) | [resolve_circulante.py](../volume1/Codigos/python/resolve_circulante.py) |
| 4.22 | Levinson algorithm | [levinson_toeplitz.py](volume1/Codes/python/levinson_toeplitz.py) | [levinson_toeplitz.py](../volume1/Codigos/python/levinson_toeplitz.py) |
| 4.23 | Symbolic elimination | [symbolic_elimination.py](volume1/Codes/python/symbolic_elimination.py) | [eliminacao_simbolica.py](../volume1/Codigos/python/eliminacao_simbolica.py) |
| 4.24 | Minimum degree ordering | [minimum_degree.py](volume1/Codes/python/minimum_degree.py) | [grau_minimo.py](../volume1/Codigos/python/grau_minimo.py) |
| 4.25 | Nested dissection of a rectangular grid | [nested_dissection.py](volume1/Codes/python/nested_dissection.py) | [dissecao_aninhada.py](../volume1/Codigos/python/dissecao_aninhada.py) |
| 5.1 | Affine transformation in homogeneous coordinates | [homogeneous.py](volume1/Codes/python/homogeneous.py) | [homogenea.py](../volume1/Codigos/python/homogenea.py) |
| 5.2 | Polynomial fitting by least squares | [polynomial_fit.py](volume1/Codes/python/polynomial_fit.py) | [ajuste_polinomial.py](../volume1/Codigos/python/ajuste_polinomial.py) |
| 5.3 | Poisson equation on the square by finite differences | [poisson2d.py](volume1/Codes/python/poisson2d.py) | [poisson2d.py](../volume1/Codigos/python/poisson2d.py) |
| 5.4 | Sine transform by the FFT | [sine_transform.py](volume1/Codes/python/sine_transform.py) | [transf_senos.py](../volume1/Codigos/python/transf_senos.py) |
| 5.5 | Fast solution of the Poisson equation | [fast_poisson.py](volume1/Codes/python/fast_poisson.py) | [poisson_rapida.py](../volume1/Codigos/python/poisson_rapida.py) |
| 5.6 | Currents and potentials of an electrical network | [electrical_network.py](volume1/Codes/python/electrical_network.py) | [rede_eletrica.py](../volume1/Codigos/python/rede_eletrica.py) |
| 5.7 | Best rank-$k$ approximation by the truncated SVD | [rank_approximation.py](volume1/Codes/python/rank_approximation.py) | [aproximacao_posto.py](../volume1/Codigos/python/aproximacao_posto.py) |
| 5.8 | Image restoration by Tikhonov and transforms | [restore_image.py](volume1/Codes/python/restore_image.py) | [restaura_imagem.py](../volume1/Codigos/python/restaura_imagem.py) |
| 5.9 | PageRank by solving a linear system | [pagerank.py](volume1/Codes/python/pagerank.py) | [pagerank.py](../volume1/Codigos/python/pagerank.py) |
| 5.10 | Stiffness matrix of an elastic triangle | [elastic_triangle.py](volume1/Codes/python/elastic_triangle.py) | [triangulo_elastico.py](../volume1/Codigos/python/triangulo_elastico.py) |
| 5.11 | Assembly of the stiffness matrix | [assemble_stiffness.py](volume1/Codes/python/assemble_stiffness.py) | [monta_rigidez.py](../volume1/Codigos/python/monta_rigidez.py) |
| 5.12 | Solution with a fixed base and several load cases | [solve_supported.py](volume1/Codes/python/solve_supported.py) | [resolve_apoiado.py](../volume1/Codigos/python/resolve_apoiado.py) |

### Only in the repository

| File | What it does |
|---|---|
| [dam_loads.py](volume1/Codes/python/dam_loads.py) | Forces at the points of the mesh: self-weight, in kN/m\^3, and water pressure on the face x = 0, with the water level h in meters |
| [dam_mesh.py](volume1/Codes/python/dam_mesh.py) | Mesh of the Koyna cross section: 3n layers of n quadrilaterals, each split into two triangles |
| [reproduce_tables.py](volume1/Codes/python/reproduce_tables.py) | Recomputes the numbers, tables, and figures calculated in Chapters 4 and 5 with the codes of the book |
| [special_matrices.py](volume1/Codes/python/special_matrices.py) | Gathers the functions of Volume 1, one per file in this folder |

## Volume 2: Eigenvalues and Singular Values

### Printed in the book

| Code | Description | File | Portuguese |
|---|---|---|---|
| 1.1 | Elementary addition similarity, accumulated in $S$ | [sim_addition.py](volume2/Codes/python/sim_addition.py) | [sem_soma.py](../volume2/Codigos/python/sem_soma.py) |
| 1.2 | Separation of the eigenvalues of a triangular matrix | [split_triangular.py](volume2/Codes/python/split_triangular.py) | [separa_triangular.py](../volume2/Codigos/python/separa_triangular.py) |
| 1.3 | Reduction to Hessenberg form by Gauss transformations | [hess_gauss.py](volume2/Codes/python/hess_gauss.py) | [hess_gauss.py](../volume2/Codigos/python/hess_gauss.py) |
| 1.4 | Sylvester equation with triangular matrices | [tri_sylvester.py](volume2/Codes/python/tri_sylvester.py) | [sylvester_tri.py](../volume2/Codigos/python/sylvester_tri.py) |
| 1.5 | Companion matrix | [companion.py](volume2/Codes/python/companion.py) | [companheira.py](../volume2/Codigos/python/companheira.py) |
| 1.6 | Jordan form of a strictly triangular matrix | [nilpotent_jordan.py](volume2/Codes/python/nilpotent_jordan.py) | [jordan_nilpotente.py](../volume2/Codigos/python/jordan_nilpotente.py) |
| 2.1 | Gershgorin disks | [gershgorin.py](volume2/Codes/python/gershgorin.py) | [gershgorin.py](../volume2/Codigos/python/gershgorin.py) |
| 2.2 | Condition numbers of the eigenvalues | [eigenvalue_cond.py](volume2/Codes/python/eigenvalue_cond.py) | [cond_autovalores.py](../volume2/Codigos/python/cond_autovalores.py) |
| 3.1 | Power method | [power_method.py](volume2/Codes/python/power_method.py) | [potencia.py](../volume2/Codigos/python/potencia.py) |
| 3.2 | Inverse iteration with a fixed shift | [inverse_iter.py](volume2/Codes/python/inverse_iter.py) | [iter_inversa.py](../volume2/Codigos/python/iter_inversa.py) |
| 3.3 | Rayleigh quotient iteration | [rayleigh_iter.py](volume2/Codes/python/rayleigh_iter.py) | [iter_rayleigh.py](../volume2/Codigos/python/iter_rayleigh.py) |
| 3.4 | Deflation by a Householder reflection | [hous_deflation.py](volume2/Codes/python/hous_deflation.py) | [deflacao_hous.py](../volume2/Codigos/python/deflacao_hous.py) |
| 3.5 | Subspace iteration | [subspace_iter.py](volume2/Codes/python/subspace_iter.py) | [iter_subespacos.py](../volume2/Codigos/python/iter_subespacos.py) |
| 4.1 | Similarity by a Householder reflection | [sim_hous.py](volume2/Codes/python/sim_hous.py) | [semel_hous.py](../volume2/Codigos/python/semel_hous.py) |
| 4.2 | Reduction to Hessenberg form by Householder reflections | [hess_hous.py](volume2/Codes/python/hess_hous.py) | [hess_hous.py](../volume2/Codigos/python/hess_hous.py) |
| 4.3 | One step of the $QR$ algorithm with an explicit shift | [shifted_qr.py](volume2/Codes/python/shifted_qr.py) | [qr_translacao.py](../volume2/Codigos/python/qr_translacao.py) |
| 4.4 | Francis's implicit double step | [francis_step.py](volume2/Codes/python/francis_step.py) | [passo_francis.py](../volume2/Codigos/python/passo_francis.py) |
| 4.5 | Separation of a block of order 2 with real eigenvalues | [split_block2.py](volume2/Codes/python/split_block2.py) | [separa_bloco2.py](../volume2/Codigos/python/separa_bloco2.py) |
| 4.6 | Real Schur form by the Francis algorithm | [schur_francis.py](volume2/Codes/python/schur_francis.py) | [schur_francis.py](../volume2/Codigos/python/schur_francis.py) |
| 4.7 | Eigenvectors of an upper triangular matrix | [tri_eigenvectors.py](volume2/Codes/python/tri_eigenvectors.py) | [autovetores_tri.py](../volume2/Codigos/python/autovetores_tri.py) |
| 4.8 | Unitary matrix of order 2 that zeros the second coordinate | [rot_c.py](volume2/Codes/python/rot_c.py) | [rot_c.py](../volume2/Codigos/python/rot_c.py) |
| 4.9 | From the real to the complex Schur form | [complex_schur.py](volume2/Codes/python/complex_schur.py) | [schur_complexa.py](../volume2/Codigos/python/schur_complexa.py) |
| 4.10 | Swap of two neighboring eigenvalues in the Schur form | [swap_schur.py](volume2/Codes/python/swap_schur.py) | [troca_schur.py](../volume2/Codigos/python/troca_schur.py) |
| 4.11 | Balancing by scalings with powers of 2 | [balance.py](volume2/Codes/python/balance.py) | [balanceia.py](../volume2/Codigos/python/balanceia.py) |
| 5.1 | Reduction of a symmetric matrix to tridiagonal form | [tridiag_hous.py](volume2/Codes/python/tridiag_hous.py) | [tridiag_hous.py](../volume2/Codigos/python/tridiag_hous.py) |
| 5.2 | Tridiagonal $QR$ algorithm with the Wilkinson shift | [tridiag_qr.py](volume2/Codes/python/tridiag_qr.py) | [qr_tridiag.py](../volume2/Codigos/python/qr_tridiag.py) |
| 5.3 | Cyclic Jacobi method | [sym_jacobi.py](volume2/Codes/python/sym_jacobi.py) | [jacobi_sim.py](../volume2/Codigos/python/jacobi_sim.py) |
| 5.4 | Count of eigenvalues by the signs of the pivots | [count_smaller.py](volume2/Codes/python/count_smaller.py) | [conta_menores.py](../volume2/Codigos/python/conta_menores.py) |
| 5.5 | Computation of an eigenvalue by bisection | [tri_bisection.py](volume2/Codes/python/tri_bisection.py) | [bissecao_tri.py](../volume2/Codigos/python/bissecao_tri.py) |
| 5.6 | Eigenvalues and eigenvectors of a diagonal matrix plus one of rank 1 | [rank1_diag.py](volume2/Codes/python/rank1_diag.py) | [posto1_diag.py](../volume2/Codigos/python/posto1_diag.py) |
| 5.7 | Divide and conquer for tridiagonal matrices | [divide_conquer.py](volume2/Codes/python/divide_conquer.py) | [dividir_conquistar.py](../volume2/Codigos/python/dividir_conquistar.py) |
| 6.1 | Reduction to bidiagonal form | [bidiag_hous.py](volume2/Codes/python/bidiag_hous.py) | [bidiag_hous.py](../volume2/Codigos/python/bidiag_hous.py) |
| 6.2 | SVD by the Golub-Kahan algorithm | [svd_golub_kahan.py](volume2/Codes/python/svd_golub_kahan.py) | [svd_golub_kahan.py](../volume2/Codigos/python/svd_golub_kahan.py) |
| 6.3 | SVD by the one-sided Jacobi method | [svd_jacobi.py](volume2/Codes/python/svd_jacobi.py) | [svd_jacobi.py](../volume2/Codigos/python/svd_jacobi.py) |
| 6.4 | Symmetric generalized problem, by Cholesky | [symmetric_gen.py](volume2/Codes/python/symmetric_gen.py) | [simetrico_gen.py](../volume2/Codigos/python/simetrico_gen.py) |
| 6.5 | Reduction to Hessenberg-triangular form | [hess_tri.py](volume2/Codes/python/hess_tri.py) | [hess_tri.py](../volume2/Codigos/python/hess_tri.py) |
| 6.6 | $QZ$ algorithm with a single shift, in complex arithmetic | [simple_qz.py](volume2/Codes/python/simple_qz.py) | [qz_simples.py](../volume2/Codigos/python/qz_simples.py) |
| 7.1 | Arnoldi method | [arnoldi.py](volume2/Codes/python/arnoldi.py) | [arnoldi.py](../volume2/Codigos/python/arnoldi.py) |
| 7.2 | Lanczos method, with optional reorthogonalization | [lanczos.py](volume2/Codes/python/lanczos.py) | [lanczos.py](../volume2/Codigos/python/lanczos.py) |
| 7.3 | Lanczos with restarting | [restarted_lanczos.py](volume2/Codes/python/restarted_lanczos.py) | [lanczos_reinicio.py](../volume2/Codigos/python/lanczos_reinicio.py) |
| 7.4 | Eigenvalues close to a shift | [shift_invert.py](volume2/Codes/python/shift_invert.py) | [inverte_desloca.py](../volume2/Codigos/python/inverte_desloca.py) |
| 7.5 | Lanczos bidiagonalization | [bidiag_lanczos.py](volume2/Codes/python/bidiag_lanczos.py) | [bidiag_lanczos.py](../volume2/Codigos/python/bidiag_lanczos.py) |
| 8.1 | Exponential of a matrix by scaling and Padé | [expm_pade.py](volume2/Codes/python/expm_pade.py) | [expm_pade.py](../volume2/Codigos/python/expm_pade.py) |
| 8.2 | Discrete Laplacian on an arbitrary region | [region_laplacian.py](volume2/Codes/python/region_laplacian.py) | [laplaciano_regiao.py](../volume2/Codigos/python/laplaciano_regiao.py) |
| 8.3 | PageRank by the power method | [power_pagerank.py](volume2/Codes/python/power_pagerank.py) | [pagerank_potencia.py](../volume2/Codigos/python/pagerank_potencia.py) |
| 8.4 | Fiedler vector | [fiedler.py](volume2/Codes/python/fiedler.py) | [fiedler.py](../volume2/Codigos/python/fiedler.py) |
| 8.5 | Mass matrix of a mesh, stored as a vector | [mesh_mass.py](volume2/Codes/python/mesh_mass.py) | [massa_malha.py](../volume2/Codigos/python/massa_malha.py) |
| 8.6 | Maximum displacements of each mode | [spectral_response.py](volume2/Codes/python/spectral_response.py) | [resposta_espectral.py](../volume2/Codigos/python/resposta_espectral.py) |

### Only in the repository

| File | What it does |
|---|---|
| [assemble_stiffness.py](volume2/Codes/python/assemble_stiffness.py) | Stiffness matrix K, the sum of the stiffnesses K\_e of the triangles T, with vertices in the rows of P |
| [dam_loads.py](volume2/Codes/python/dam_loads.py) | Forces at the points of the mesh: self-weight, in kN/m\^3, and water pressure on the face x = 0, with the water level h in meters |
| [dam_mesh.py](volume2/Codes/python/dam_mesh.py) | Mesh of the Koyna cross section: 3n layers of n quadrilaterals, each split into two triangles |
| [elastic_triangle.py](volume2/Codes/python/elastic_triangle.py) | Stiffness K\_e = a B\^T C B of an elastic triangle of thickness 1, with vertices in the rows of X |
| [examples_volume2.py](volume2/Codes/python/examples_volume2.py) | Recomputes the numbers of the examples of Volume 2 |
| [figures.py](volume2/Codes/python/figures.py) | Draws the numerical figures of Volume 2 (NumPy, SciPy, and Matplotlib) |
| [householder.py](volume2/Codes/python/householder.py) | Returns v and alpha such that H\_v x = alpha e\_1, with H\_v = I - 2 v v\^T / (v\^T v) |
| [koyna_volume2.py](volume2/Codes/python/koyna_volume2.py) | Koyna dam, Section 8.6: recomputes the numbers and the figures |
| [matrix_eigenvalues.py](volume2/Codes/python/matrix_eigenvalues.py) | Gathers the functions of Volume 2, one per file in this folder |
| [mesh_stresses.py](volume2/Codes/python/mesh_stresses.py) | Stresses in the triangles T, with C the Hooke matrix |
| [rot_givens.py](volume2/Codes/python/rot_givens.py) | Returns c and s of the rotation that takes (xi, xj) to (r, 0), with r >= 0 |
| [solve_supported.py](volume2/Codes/python/solve_supported.py) | Solves K U = F, with the first m unknowns equal to zero, by banded Cholesky |
| [test_volume2.py](volume2/Codes/python/test_volume2.py) | Tests the codes of Volume 2 |

## Volume 3: Iterative Methods

### Printed in the book

| Code | Description | File | Portuguese |
|---|---|---|---|
| 1.1 | From a full matrix to the CSR format | [build_csr.py](volume3/Codes/python/build_csr.py) | [monta_csr.py](../volume3/Codigos/python/monta_csr.py) |
| 1.2 | Product $Ax$ in the CSR format | [csr_product.py](volume3/Codes/python/csr_product.py) | [prod_csr.py](../volume3/Codigos/python/prod_csr.py) |
| 1.3 | Product by the Poisson matrix, without the matrix | [poisson3d_product.py](volume3/Codes/python/poisson3d_product.py) | [prod_poisson3d.py](../volume3/Codigos/python/prod_poisson3d.py) |
| 1.4 | Relaxation of the coordinates in a given order | [relax.py](volume3/Codes/python/relax.py) | [relaxa.py](../volume3/Codigos/python/relaxa.py) |
| 1.5 | The correction formula | [correct.py](volume3/Codes/python/correct.py) | [corrige.py](../volume3/Codigos/python/corrige.py) |
| 2.1 | One SOR sweep | [sor.py](volume3/Codes/python/sor.py) | [sor.py](../volume3/Codigos/python/sor.py) |
| 2.2 | Kaczmarz method | [kaczmarz.py](volume3/Codes/python/kaczmarz.py) | [kaczmarz.py](../volume3/Codigos/python/kaczmarz.py) |
| 2.3 | Chebyshev acceleration | [chebyshev.py](volume3/Codes/python/chebyshev.py) | [chebyshev.py](../volume3/Codigos/python/chebyshev.py) |
| 3.1 | Conjugate gradients | [conjgrad.py](volume3/Codes/python/conjgrad.py) | [gradconj.py](../volume3/Codigos/python/gradconj.py) |
| 4.1 | GMRES, with modified Gram-Schmidt and Givens rotations | [gmres.py](volume3/Codes/python/gmres.py) | [gmres.py](../volume3/Codigos/python/gmres.py) |
| 4.2 | Restarted GMRES | [gmres_m.py](volume3/Codes/python/gmres_m.py) | [gmres_m.py](../volume3/Codigos/python/gmres_m.py) |
| 4.3 | MINRES | [minres.py](volume3/Codes/python/minres.py) | [minres.py](../volume3/Codigos/python/minres.py) |
| 4.4 | BiCGSTAB | [bicgstab.py](volume3/Codes/python/bicgstab.py) | [bicgstab.py](../volume3/Codigos/python/bicgstab.py) |
| 5.1 | Preconditioned conjugate gradients | [pcg.py](volume3/Codes/python/pcg.py) | [gradprec.py](../volume3/Codigos/python/gradprec.py) |
| 5.2 | Incomplete Cholesky, without fill-in | [inc_chol.py](volume3/Codes/python/inc_chol.py) | [cholinc.py](../volume3/Codigos/python/cholinc.py) |
| 5.3 | Additive Schwarz | [schwarz.py](volume3/Codes/python/schwarz.py) | [schwarz.py](../volume3/Codigos/python/schwarz.py) |
| 5.4 | Flexible GMRES | [fgmres.py](volume3/Codes/python/fgmres.py) | [fgmres.py](../volume3/Codigos/python/fgmres.py) |
| 5.5 | Preconditioned MINRES | [prec_minres.py](volume3/Codes/python/prec_minres.py) | [minres_prec.py](../volume3/Codigos/python/minres_prec.py) |
| 6.1 | Linear interpolation in any dimension | [interpolate.py](volume3/Codes/python/interpolate.py) | [interpola.py](../volume3/Codigos/python/interpola.py) |
| 6.2 | The matrices of all the levels | [hierarchy.py](volume3/Codes/python/hierarchy.py) | [hierarquia.py](../volume3/Codigos/python/hierarquia.py) |
| 6.3 | One multigrid cycle | [cycle.py](volume3/Codes/python/cycle.py) | [ciclo.py](../volume3/Codigos/python/ciclo.py) |
| 6.4 | Full multigrid | [full_multigrid.py](volume3/Codes/python/full_multigrid.py) | [completo.py](../volume3/Codigos/python/completo.py) |
| 7.1 | Strong connections | [strong.py](volume3/Codes/python/strong.py) | [fortes.py](../volume3/Codigos/python/fortes.py) |
| 7.2 | The choice of the coarse points | [coarse_points.py](volume3/Codes/python/coarse_points.py) | [grossos.py](../volume3/Codigos/python/grossos.py) |
| 7.3 | Classical interpolation | [interp_rs.py](volume3/Codes/python/interp_rs.py) | [interp_rs.py](../volume3/Codigos/python/interp_rs.py) |
| 7.4 | Formation of the aggregates | [aggregate.py](volume3/Codes/python/aggregate.py) | [agrega.py](../volume3/Codigos/python/agrega.py) |
| 7.5 | Interpolation by smoothed aggregation | [interp_sa.py](volume3/Codes/python/interp_sa.py) | [interp_sa.py](../volume3/Codigos/python/interp_sa.py) |
| 8.1 | Conjugate gradients for least squares | [cgls.py](volume3/Codes/python/cgls.py) | [cgls.py](../volume3/Codigos/python/cgls.py) |
| 8.2 | LSQR | [lsqr.py](volume3/Codes/python/lsqr.py) | [lsqr.py](../volume3/Codigos/python/lsqr.py) |
| 8.3 | Landweber iteration | [landweber.py](volume3/Codes/python/landweber.py) | [landweber.py](../volume3/Codigos/python/landweber.py) |
| 9.1 | Heat equation, with implicit Euler and conjugate gradients | [heat.py](volume3/Codes/python/heat.py) | [calor.py](../volume3/Codigos/python/calor.py) |
| 9.2 | Tomography matrix | [tomography.py](volume3/Codes/python/tomography.py) | [tomografia.py](../volume3/Codigos/python/tomografia.py) |
| 9.3 | PageRank with Gauss-Seidel | [pagerank_gs.py](volume3/Codes/python/pagerank_gs.py) | [pagerank_gs.py](../volume3/Codigos/python/pagerank_gs.py) |
| 9.4 | Stiffness matrices of the bricks | [elastic_brick.py](volume3/Codes/python/elastic_brick.py) | [tijolo_elastico.py](../volume3/Codigos/python/tijolo_elastico.py) |
| 9.5 | Aggregation that reproduces the rigid motions | [rigid_interp.py](volume3/Codes/python/rigid_interp.py) | [interp_rigida.py](../volume3/Codigos/python/interp_rigida.py) |
| 9.6 | Picard and Newton corrections | [newton_picard.py](volume3/Codes/python/newton_picard.py) | [newton_picard.py](../volume3/Codigos/python/newton_picard.py) |
| 9.7 | Block triangular preconditioner | [saddle_prec.py](volume3/Codes/python/saddle_prec.py) | [prec_sela.py](../volume3/Codigos/python/prec_sela.py) |
| 9.8 | Schur complement by the commutator | [schur_lsc.py](volume3/Codes/python/schur_lsc.py) | [schur_lsc.py](../volume3/Codigos/python/schur_lsc.py) |

### Only in the repository

| File | What it does |
|---|---|
| [assemble_bricks.py](volume3/Codes/python/assemble_bricks.py) | Stiffness matrix K of a mesh of bricks, with Young's modulus Y[e] |
| [chap1_examples.py](volume3/Codes/python/chap1_examples.py) | Recomputes the numbers of the examples of Chapter 1 of Volume 3 |
| [chap2_3_examples.py](volume3/Codes/python/chap2_3_examples.py) | Recomputes the numbers of Chapters 2 and 3 of Volume 3 |
| [chap4_5_examples.py](volume3/Codes/python/chap4_5_examples.py) | Recomputes the numbers of Chapters 4 and 5 of Volume 3 |
| [chap6_7_examples.py](volume3/Codes/python/chap6_7_examples.py) | Recomputes the numbers of Chapters 6 and 7 of Volume 3 |
| [chap8_9_examples.py](volume3/Codes/python/chap8_9_examples.py) | Recomputes the numbers and the figures of Chapters 8 and 9 of Volume 3 |
| [cylinder_mesh.py](volume3/Codes/python/cylinder_mesh.py) | Channel of 2.2 m by 0.41 m with a cylinder of radius 0.05 and center (0.2, 0.2) |
| [cylinder_volume3.py](volume3/Codes/python/cylinder_volume3.py) | Numbers and figures of the flow around the cylinder (Chapter 9) |
| [figures.py](volume3/Codes/python/figures.py) | Computes the data of the figures of Chapters 4 and 5 (folder Figures) |
| [flow_p2.py](volume3/Codes/python/flow_p2.py) | Adds the midpoints of the sides: returns the points X of the velocity and the six of each triangle |
| [iterative_methods.py](volume3/Codes/python/iterative_methods.py) | Gathers the functions of Volume 3, one per file in this folder |
| [koyna3d_loads.py](volume3/Codes/python/koyna3d_loads.py) | Forces at the mesh points: weight of the concrete, in kN/m\^3, and water pressure on the face x = 0, with level h, in meters |
| [koyna3d_mesh.py](volume3/Codes/python/koyna3d_mesh.py) | Stretch of 100 m of the Koyna dam on a block of rock, in bricks of side close to 70/n |
| [koyna_volume3.py](volume3/Codes/python/koyna_volume3.py) | Numbers and figures of the case study of the Koyna dam in 3D (Chapter 9) |
| [poisson3d.py](volume3/Codes/python/poisson3d.py) | Poisson matrix on the cube, without the factor 1/h\^2: I x I x T + I x T x I + T x I x I, with the Kronecker product |
| [relax_largest.py](volume3/Codes/python/relax_largest.py) | Relaxation with Southwell's choice: at each step, the largest r\_i\^2/a\_{i,i} |
| [rigid_hierarchy.py](volume3/Codes/python/rigid_hierarchy.py) | Multigrid levels, as in hierarchy, where each P reproduces the columns of V on its level |
| [rigid_motions.py](volume3/Codes/python/rigid_motions.py) | The six rigid motions of the points P, one per column: three translations and three rotations |
| [steepest_descent.py](volume3/Codes/python/steepest_descent.py) | Steepest descent for A x = b, with A positive definite and prod(r) = A r |
| [test_chap1.py](volume3/Codes/python/test_chap1.py) | Tests the codes of Chapter 1 |
| [test_chap2_3.py](volume3/Codes/python/test_chap2_3.py) | Tests the codes and the results of Chapters 2 and 3 |
| [test_chap4_5.py](volume3/Codes/python/test_chap4_5.py) | Tests the codes and the results of Chapters 4 and 5 |
| [test_chap6_7.py](volume3/Codes/python/test_chap6_7.py) | Tests the codes and the results of Chapters 6 and 7 |
| [test_chap8_9.py](volume3/Codes/python/test_chap8_9.py) | Tests of the codes and of the statements of Chapters 8 and 9 of Volume 3 |
| [test_cylinder.py](volume3/Codes/python/test_cylinder.py) | Tests of the codes of the flow around the cylinder (Section 9.7) |
| [test_koyna.py](volume3/Codes/python/test_koyna.py) | Tests of the codes of the dam in 3D (Section 9.6) |

## Volume 4: Numerical Software in Practice

### Printed in the book

| Code | Description | File | Portuguese |
|---|---|---|---|
| 1.1 | Measurement of the time of a function | [best_time.py](volume4/Codes/python/best_time.py) | [mede.py](../volume4/Codigos/python/mede.py) |
| 1.2 | Verification of a solution | [verify.py](volume4/Codes/python/verify.py) | [confere.py](../volume4/Codigos/python/confere.py) |
| 2.1 | Product of matrices in blocks | [block_product.py](volume4/Codes/python/block_product.py) | [produto_blocos.py](../volume4/Codigos/python/produto_blocos.py) |
| 2.2 | $PA=LU$ decomposition in blocks | [block_lu.py](volume4/Codes/python/block_lu.py) | [lu_blocos.py](../volume4/Codigos/python/lu_blocos.py) |
| 3.1 | Linear system with the expert routine | [lapack_system.py](volume4/Codes/python/lapack_system.py) | [sistema_lapack.py](../volume4/Codigos/python/sistema_lapack.py) |
| 3.2 | A system of order $3$, in Fortran | [solve.f90](volume4/Codes/fortran/solve.f90) | [resolve.f90](../volume4/Codigos/fortran/resolve.f90) |
| 3.3 | The same system, in C | [solve.c](volume4/Codes/c/solve.c) | [resolve.c](../volume4/Codigos/c/resolve.c) |
| 3.4 | The same system, in C++, with Eigen | [solve_eigen.cpp](volume4/Codes/c/solve_eigen.cpp) | [resolve_eigen.cpp](../volume4/Codigos/c/resolve_eigen.cpp) |
| 3.5 | Linear system in mixed precision | [mixed_precision.py](volume4/Codes/python/mixed_precision.py) | [precisao_mista.py](../volume4/Codigos/python/precisao_mista.py) |
| 4.1 | Back substitution compiled by Numba | [compiled_subst.py](volume4/Codes/python/compiled_subst.py) | [subst_compilada.py](../volume4/Codigos/python/subst_compilada.py) |
| 5.1 | Assembly of a matrix from the connections | [assemble_edges.py](volume4/Codes/python/assemble_edges.py) | [monta_arestas.py](../volume4/Codigos/python/monta_arestas.py) |
| 5.2 | Decomposition of a sparse matrix | [sparse_factor.py](volume4/Codes/python/sparse_factor.py) | [fatora_esparsa.py](../volume4/Codigos/python/fatora_esparsa.py) |
| 6.1 | Conjugate gradients with algebraic multigrid | [cg_amg.py](volume4/Codes/python/cg_amg.py) | [cg_amg.py](../volume4/Codigos/python/cg_amg.py) |
| 6.2 | Counting eigenvalues by inertia | [count_eigenvalues.py](volume4/Codes/python/count_eigenvalues.py) | [conta_autovalores.py](../volume4/Codigos/python/conta_autovalores.py) |
| 7.1 | A system solved by PETSc | [petsc_solve.py](volume4/Codes/python/petsc_solve.py) | [resolve_petsc.py](../volume4/Codigos/python/resolve_petsc.py) |
| 7.2 | Conjugate gradients with BoomerAMG | [solve_hypre.c](volume4/Codes/c/solve_hypre.c) | [resolve_hypre.c](../volume4/Codigos/c/resolve_hypre.c) |
| 7.3 | Conjugate gradients of Belos with the multigrid of MueLu | [solve_muelu.cpp](volume4/Codes/trilinos/solve_muelu.cpp) | [resolve_muelu.cpp](../volume4/Codigos/trilinos/resolve_muelu.cpp) |
| 7.4 | Eigenvalues close to a number, by SLEPc | [slepc_eigenvalues.py](volume4/Codes/python/slepc_eigenvalues.py) | [autoval_slepc.py](../volume4/Codigos/python/autoval_slepc.py) |
| 7.5 | All the eigenvalues of an interval, by SLEPc | [slepc_slice.py](volume4/Codes/python/slepc_slice.py) | [fatia_slepc.py](../volume4/Codigos/python/fatia_slepc.py) |
| 8.1 | Conjugate gradients with MPI | [parallel_cg.py](volume4/Codes/python/parallel_cg.py) | [gc_paralelo.py](../volume4/Codigos/python/gc_paralelo.py) |
| 8.2 | The matrix divided among the processes | [solve_scalapack.f90](volume4/Codes/fortran/solve_scalapack.f90) | [resolve_scalapack.f90](../volume4/Codigos/fortran/resolve_scalapack.f90) |
| 8.3 | The same program on the processor and on the card | [solve_xp.py](volume4/Codes/python/solve_xp.py) | [resolve_xp.py](../volume4/Codigos/python/resolve_xp.py) |
| 9.1 | Sparse decomposition, with a tolerance in the symmetry | [better_factor.py](volume4/Codes/python/better_factor.py) | [fatora_melhor.py](../volume4/Codigos/python/fatora_melhor.py) |
| 9.2 | The six rigid motions | [rigid_motions.py](volume4/Codes/python/rigid_motions.py) | [rigidos.py](../volume4/Codigos/python/rigidos.py) |
| 9.3 | A system with blocks and rigid motions, by PETSc | [block_solve.py](volume4/Codes/python/block_solve.py) | [resolve_blocos.py](../volume4/Codigos/python/resolve_blocos.py) |
| 9.4 | Block and rigid motions in MueLu | [koyna_muelu.cpp](volume4/Codes/trilinos/koyna_muelu.cpp) | [koyna_muelu.cpp](../volume4/Codigos/trilinos/koyna_muelu.cpp) |
| 9.5 | Randomized SVD | [random_svd.py](volume4/Codes/python/random_svd.py) | [svd_sorteada.py](../volume4/Codigos/python/svd_sorteada.py) |

### Only in the repository

| File | What it does |
|---|---|
| [chap1_2_examples.py](volume4/Codes/python/chap1_2_examples.py) | Reproduces the numbers of Chapters 1 and 2 of volume 4 |
| [chap3_4_examples.py](volume4/Codes/python/chap3_4_examples.py) | Reproduces the numbers of Chapters 3 and 4 of volume 4 |
| [chap5_examples.py](volume4/Codes/python/chap5_examples.py) | Reproduces the numbers of Chapter 5 of volume 4 |
| [chap6_examples.py](volume4/Codes/python/chap6_examples.py) | Reproduces the numbers of Chapter 6 of volume 4 |
| [chap7_examples.py](volume4/Codes/python/chap7_examples.py) | Reproduces the numbers of PETSc and SLEPc in Chapter 7 |
| [chap7_slepc.py](volume4/Codes/python/chap7_slepc.py) | Reproduces the numbers of SLEPc in Chapter 7 |
| [chap7_svd.py](volume4/Codes/python/chap7_svd.py) | The smallest singular values by SLEPc, Chapter 7 |
| [chap8_examples.py](volume4/Codes/python/chap8_examples.py) | Redoes the measurements of Chapter 8 |
| [chap9_examples.py](volume4/Codes/python/chap9_examples.py) | Redoes the measurements of the second half of Chapter 9 |
| [chap9_koyna.py](volume4/Codes/python/chap9_koyna.py) | Measurements of the Koyna dam, Chapter 9 |
| [chap9_modes.py](volume4/Codes/python/chap9_modes.py) | Frequencies of the Koyna dam in 3D by SLEPc |
| [cube_mesh.py](volume4/Codes/python/cube_mesh.py) | Matrix of -div(c grad u), without the factor 1/h\^2, on a grid with shape = (n1, n2) or (n1, n2, n3) |
| [figure_koyna.py](volume4/Codes/python/figure_koyna.py) | Figure of Chapter 9: mesh with n = 7 and the first two modes |
| [figures_vol4.py](volume4/Codes/python/figures_vol4.py) | Figures of Chapters 2, 5 and 6 of volume 4 |
| [koyna_problem.py](volume4/Codes/python/koyna_problem.py) | System of the Koyna dam in three dimensions |
| [mesh_3d.py](volume4/Codes/python/mesh_3d.py) | Mesh of hexahedra of a stretch of length L of the Koyna dam, on a block of rock |
| [stiffness_3d.py](volume4/Codes/python/stiffness_3d.py) | Stiffness and mass matrices of a mesh of hexahedra with 8 vertices |
| [test_parallel.py](volume4/Codes/python/test_parallel.py) | Tests of the codes of Chapters 7 and 8 that use MPI |
| [test_vol4.py](volume4/Codes/python/test_vol4.py) | Tests of the codes of volume 4, Chapters 1 to 6 |
| [write_matrix.py](volume4/Codes/python/write_matrix.py) | Writes the Koyna dam to a binary file, for the C++ program |
