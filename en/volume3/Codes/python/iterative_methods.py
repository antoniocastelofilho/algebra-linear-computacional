"""Gathers the functions of Volume 3, one per file in this folder.

Usage: from iterative_methods import *
"""
from poisson3d import poisson3d
from build_csr import build_csr
from csr_product import csr_product
from poisson3d_product import poisson3d_product
from correct import correct
from relax import relax
from relax_largest import relax_largest
from sor import sor
from kaczmarz import kaczmarz
from chebyshev import chebyshev
from steepest_descent import steepest_descent
from conjgrad import conjgrad
from gmres import gmres
from gmres_m import gmres_m
from minres import minres
from bicgstab import bicgstab
from pcg import pcg
from inc_chol import inc_chol
from schwarz import schwarz
from prec_minres import prec_minres
from fgmres import fgmres
from interpolate import interpolate
from hierarchy import hierarchy
from cycle import cycle
from full_multigrid import full_multigrid
from strong import strong
from coarse_points import coarse_points
from interp_rs import interp_rs
from aggregate import aggregate
from interp_sa import interp_sa
from cgls import cgls
from lsqr import lsqr
from landweber import landweber
from tomography import tomography
from pagerank_gs import pagerank_gs
from heat import heat
from elastic_brick import elastic_brick
from koyna3d_mesh import koyna3d_mesh
from assemble_bricks import assemble_bricks
from koyna3d_loads import koyna3d_loads
from rigid_motions import rigid_motions
from rigid_interp import rigid_interp
from rigid_hierarchy import rigid_hierarchy
from cylinder_mesh import cylinder_mesh
from flow_p2 import p2_points, stokes_p2p1, p2_convection
from newton_picard import newton_picard
from saddle_prec import saddle_prec
from schur_lsc import schur_lsc
