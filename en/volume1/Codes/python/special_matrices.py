"""Gathers the functions of Volume 1, one per file in this folder.

Usage: from special_matrices import *
"""

# Chapter 2
from gauss_transform import gauss_transform
from householder import householder
from rot_givens import rot_givens

# Chapter 3
from simple_lu import simple_lu
from lu_pivot import lu_pivot
from simple_cholesky import simple_cholesky
from qr_householder import qr_householder
from qr_givens import qr_givens

# Chapter 4
from forward_subst import forward_subst
from back_subst import back_subst
from solve_plu import solve_plu
from refinement import refinement
from equilibrate import equilibrate
from estimate_cond1 import estimate_cond1
from sherman_morrison import sherman_morrison
from ldlt_bk import ldlt_bk
from solve_ldlt import solve_ldlt
from ls_householder import ls_householder
from gram_schmidt import gram_schmidt
from qr_rank1 import qr_rank1
from chol_update import chol_update
from chol_downdate import chol_downdate
from minimum_norm import minimum_norm
from qr_column_pivoting import qr_column_pivoting
from constrained_ls import constrained_ls
from tikhonov import tikhonov
from thomas import thomas
from recursive_fft import recursive_fft
from solve_circulant import solve_circulant
from levinson_toeplitz import levinson_toeplitz
from symbolic_elimination import symbolic_elimination
from minimum_degree import minimum_degree
from nested_dissection import nested_dissection

# Chapter 5
from homogeneous import homogeneous
from polynomial_fit import polynomial_fit
from poisson2d import poisson2d
from sine_transform import sine_transform
from fast_poisson import fast_poisson
from electrical_network import electrical_network
from rank_approximation import rank_approximation
from restore_image import restore_image
from pagerank import pagerank
from elastic_triangle import elastic_triangle
from dam_mesh import dam_mesh
from assemble_stiffness import assemble_stiffness
from dam_loads import dam_loads
from solve_supported import solve_supported
