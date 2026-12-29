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
