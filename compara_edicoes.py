"""Compara os códigos em português com os códigos em inglês.
Compares the codes in Portuguese with the codes in English.

Uso / usage: python3 compara_edicoes.py

1. Cada função em inglês deve ser igual à função em português,
   a menos dos nomes, das descrições e dos comentários.
   Each function in English must equal the one in Portuguese,
   except for names, descriptions, and comments.
2. Os programas que refazem as tabelas devem escrever os mesmos
   números. The programs that recompute the tables must print
   the same numbers.
"""
import ast
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
# volume: lista de (programa em português, programa em inglês, seções dos dois)
PROGRAMAS = {1: [('reproduz_tabelas', 'reproduce_tables', {
    'hilbert': 'hilbert', 'condicao': 'conditioning',
    'indefinidas': 'indefinite', 'lauchli': 'lauchli',
    'sensibilidade': 'sensitivity', 'atualizacao': 'updating',
    'tikhonov': 'tikhonov', 'toeplitz': 'toeplitz',
    'ajuste': 'fitting', 'poisson': 'poisson',
    'preenchimento': 'fill_in', 'ordenacoes': 'orderings',
    'rede': 'network', 'imagem': 'image', 'pca': 'pca',
    'restauracao': 'restoration', 'pagerank': 'pagerank',
    'koyna': 'koyna'})],
    2: [('exemplos_volume2', 'examples_volume2', {c: c for c in '12345678'}),
        ('koyna_volume2', 'koyna_volume2', {
            'tabela': 'table', 'agua': 'water', 'sismos': 'quakes'})],
    # só as partes rápidas e sem tempos / only the quick parts
    3: [('cap2_3_exemplos', 'chap2_3_examples', {'2': '2'}),
        ('cap4_5_exemplos', 'chap4_5_examples', {'4': '4'}),
        ('cap6_7_exemplos', 'chap6_7_examples',
         {c: c for c in ('6b', '6c', '7b', '7c')}),
        ('cap8_9_exemplos', 'chap8_9_examples', {'92': '92'}),
        ('koyna_volume3', 'koyna_volume3',
         {'fisica 7': 'physics 7'}),
        ('cilindro_volume3', 'cylinder_volume3',
         {'resultado 8': 'result 8'})],
    # pede os programas de environment.yml / needs environment.yml
    4: [('cap1_2_exemplos', 'chap1_2_examples', {'1b': '1b'}),
        ('cap3_4_exemplos', 'chap3_4_examples', {'3a': '3a'}),
        ('cap6_exemplos', 'chap6_examples', {'6a': '6a'}),
        ('cap9_modos', 'chap9_modes', {'7': '7'})]}
NOMES = {1: {'ajuste_polinomial': 'polynomial_fit',
     'aproximacao_posto': 'rank_approximation',
     'chol_soma': 'chol_update',
     'chol_subtrai': 'chol_downdate',
     'cholesky_simples': 'simple_cholesky',
     'dissecao_aninhada': 'nested_dissection',
     'eliminacao_simbolica': 'symbolic_elimination',
     'equilibra': 'equilibrate',
     'estima_cond1': 'estimate_cond1',
     'fft_recursiva': 'recursive_fft',
     'forcas_barragem': 'dam_loads',
     'gram_schmidt': 'gram_schmidt',
     'grau_minimo': 'minimum_degree',
     'homogenea': 'homogeneous',
     'householder': 'householder',
     'ldlt_bk': 'ldlt_bk',
     'levinson_toeplitz': 'levinson_toeplitz',
     'lu_pivo': 'lu_pivot',
     'lu_simples': 'simple_lu',
     'malha_barragem': 'dam_mesh',
     'mat_gauss': 'gauss_transform',
     'monta_rigidez': 'assemble_stiffness',
     'mq_householder': 'ls_householder',
     'mq_restricoes': 'constrained_ls',
     'norma_minima': 'minimum_norm',
     'pagerank': 'pagerank',
     'poisson2d': 'poisson2d',
     'poisson_rapida': 'fast_poisson',
     'qr_givens': 'qr_givens',
     'qr_householder': 'qr_householder',
     'qr_pivo_colunas': 'qr_column_pivoting',
     'qr_posto1': 'qr_rank1',
     'rede_eletrica': 'electrical_network',
     'refinamento': 'refinement',
     'resolve_apoiado': 'solve_supported',
     'resolve_circulante': 'solve_circulant',
     'resolve_ldlt': 'solve_ldlt',
     'resolve_plu': 'solve_plu',
     'restaura_imagem': 'restore_image',
     'rot_givens': 'rot_givens',
     'sherman_morrison': 'sherman_morrison',
     'subst_progressiva': 'forward_subst',
     'subst_regressiva': 'back_subst',
     'thomas': 'thomas',
     'tikhonov': 'tikhonov',
     'transf_senos': 'sine_transform',
     'triangulo_elastico': 'elastic_triangle'},
     2: {'arnoldi': 'arnoldi',
     'autovetores_tri': 'tri_eigenvectors',
     'balanceia': 'balance',
     'bidiag_hous': 'bidiag_hous',
     'bidiag_lanczos': 'bidiag_lanczos',
     'bissecao_tri': 'tri_bisection',
     'companheira': 'companion',
     'cond_autovalores': 'eigenvalue_cond',
     'conta_menores': 'count_smaller',
     'deflacao_hous': 'hous_deflation',
     'dividir_conquistar': 'divide_conquer',
     'expm_pade': 'expm_pade',
     'fiedler': 'fiedler',
     'forcas_barragem': 'dam_loads',
     'gershgorin': 'gershgorin',
     'hess_gauss': 'hess_gauss',
     'hess_hous': 'hess_hous',
     'hess_tri': 'hess_tri',
     'householder': 'householder',
     'inverte_desloca': 'shift_invert',
     'iter_inversa': 'inverse_iter',
     'iter_rayleigh': 'rayleigh_iter',
     'iter_subespacos': 'subspace_iter',
     'jacobi_sim': 'sym_jacobi',
     'jordan_nilpotente': 'nilpotent_jordan',
     'lanczos': 'lanczos',
     'lanczos_reinicio': 'restarted_lanczos',
     'laplaciano_regiao': 'region_laplacian',
     'malha_barragem': 'dam_mesh',
     'massa_malha': 'mesh_mass',
     'monta_rigidez': 'assemble_stiffness',
     'pagerank_potencia': 'power_pagerank',
     'passo_francis': 'francis_step',
     'posto1_diag': 'rank1_diag',
     'potencia': 'power_method',
     'qr_translacao': 'shifted_qr',
     'qr_tridiag': 'tridiag_qr',
     'qz_simples': 'simple_qz',
     'resolve_apoiado': 'solve_supported',
     'resposta_espectral': 'spectral_response',
     'rot_c': 'rot_c',
     'rot_givens': 'rot_givens',
     'schur_complexa': 'complex_schur',
     'schur_francis': 'schur_francis',
     'sem_soma': 'sim_addition',
     'semel_hous': 'sim_hous',
     'separa_bloco2': 'split_block2',
     'separa_triangular': 'split_triangular',
     'simetrico_gen': 'symmetric_gen',
     'svd_golub_kahan': 'svd_golub_kahan',
     'svd_jacobi': 'svd_jacobi',
     'sylvester_tri': 'tri_sylvester',
     'tensoes_malha': 'mesh_stresses',
     'triangulo_elastico': 'elastic_triangle',
     'tridiag_hous': 'tridiag_hous',
     'troca_schur': 'swap_schur'},
     3: {'agrega': 'aggregate',
     'bicgstab': 'bicgstab',
     'calor': 'heat',
     'cgls': 'cgls',
     'chebyshev': 'chebyshev',
     'cholinc': 'inc_chol',
     'ciclo': 'cycle',
     'completo': 'full_multigrid',
     'corrige': 'correct',
     'escoamento_p2': 'flow_p2',
     'fgmres': 'fgmres',
     'forcas_koyna3d': 'koyna3d_loads',
     'fortes': 'strong',
     'gmres': 'gmres',
     'gmres_m': 'gmres_m',
     'gradconj': 'conjgrad',
     'gradprec': 'pcg',
     'grossos': 'coarse_points',
     'hierarquia': 'hierarchy',
     'hierarquia_rigida': 'rigid_hierarchy',
     'interp_rigida': 'rigid_interp',
     'interp_rs': 'interp_rs',
     'interp_sa': 'interp_sa',
     'interpola': 'interpolate',
     'kaczmarz': 'kaczmarz',
     'landweber': 'landweber',
     'lsqr': 'lsqr',
     'malha_cilindro': 'cylinder_mesh',
     'malha_koyna3d': 'koyna3d_mesh',
     'maxdescida': 'steepest_descent',
     'minres': 'minres',
     'minres_prec': 'prec_minres',
     'monta_csr': 'build_csr',
     'monta_tijolos': 'assemble_bricks',
     'newton_picard': 'newton_picard',
     'pagerank_gs': 'pagerank_gs',
     'poisson3d': 'poisson3d',
     'prec_sela': 'saddle_prec',
     'prod_csr': 'csr_product',
     'prod_poisson3d': 'poisson3d_product',
     'relaxa': 'relax',
     'relaxa_maior': 'relax_largest',
     'rigidos': 'rigid_motions',
     'schur_lsc': 'schur_lsc',
     'schwarz': 'schwarz',
     'sor': 'sor',
     'tijolo_elastico': 'elastic_brick',
     'tomografia': 'tomography'},
     4: {'autoval_slepc': 'slepc_eigenvalues',
     'cg_amg': 'cg_amg',
     'confere': 'verify',
     'conta_autovalores': 'count_eigenvalues',
     'fatia_slepc': 'slepc_slice',
     'fatora_esparsa': 'sparse_factor',
     'fatora_melhor': 'better_factor',
     'gc_paralelo': 'parallel_cg',
     'lu_blocos': 'block_lu',
     'malha_3d': 'mesh_3d',
     'malha_cubo': 'cube_mesh',
     'mede': 'best_time',
     'monta_arestas': 'assemble_edges',
     'precisao_mista': 'mixed_precision',
     'problema_koyna': 'koyna_problem',
     'produto_blocos': 'block_product',
     'resolve_blocos': 'block_solve',
     'resolve_petsc': 'petsc_solve',
     'resolve_xp': 'solve_xp',
     'rigidez_3d': 'stiffness_3d',
     'rigidos': 'rigid_motions',
     'sistema_lapack': 'lapack_system',
     'subst_compilada': 'compiled_subst',
     'svd_sorteada': 'random_svd'}}


def forma(arquivo):
    """Árvore sintática sem descrições e com os nomes trocados
    pela ordem em que aparecem."""
    arvore = ast.parse(arquivo.read_text(encoding='utf-8'))
    ordem = {}

    def troca(nome):
        return ordem.setdefault(nome, f'n{len(ordem)}')

    for no in ast.walk(arvore):
        if isinstance(no, (ast.FunctionDef, ast.Module)) and ast.get_docstring(no) is not None:
            no.body = no.body[1:]
    for no in ast.walk(arvore):
        if isinstance(no, ast.Raise) or (   # mensagens
                isinstance(no, ast.Call)
                and ast.unparse(no.func) in ('warnings.warn', 'print')):
            for x in ast.walk(no):
                if isinstance(x, ast.Constant) and isinstance(x.value, str):
                    x.value = ''
        if isinstance(no, ast.FunctionDef):
            no.name = troca(no.name)
        elif isinstance(no, ast.Name):
            no.id = troca(no.id)
        elif isinstance(no, ast.arg):
            no.arg = troca(no.arg)
        elif isinstance(no, ast.keyword) and no.arg:
            no.arg = ordem.get(no.arg, no.arg)
        elif isinstance(no, ast.ImportFrom):
            no.module = troca(no.module)
        elif isinstance(no, ast.alias):
            no.name = troca(no.name)
    return ast.dump(arvore)


def numeros(programa, secao):
    r = subprocess.run([sys.executable, programa.name, *secao.split()],
                       capture_output=True, text=True, cwd=programa.parent)
    if r.returncode:
        raise SystemExit(f'{programa.name} {secao}:\n{r.stderr[-2000:]}')
    saida = re.sub(r'---.*', '', r.stdout)      # sem os títulos
    return re.findall(r'(?<![\w.])[-+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?', saida)


falhas = 0
for vol, programas in PROGRAMAS.items():
    if vol == 4 and find_spec('sksparse') is None:
        programas = []      # só as funções / only the functions
    pt = RAIZ/f'volume{vol}/Codigos/python'
    en = RAIZ/f'en/volume{vol}/Codes/python'
    for a, b in NOMES[vol].items():
        if forma(pt/f'{a}.py') != forma(en/f'{b}.py'):
            falhas += 1
            print(f'Volume {vol}: {a}.py e {b}.py: diferentes / different')
    print(f'Volume {vol}: {len(NOMES[vol])} funções comparadas / functions compared')
    total = 0
    for prog_pt, prog_en, secoes in programas:
        with ThreadPoolExecutor(2) as executor:
            x = list(executor.map(lambda s: numeros(pt/f'{prog_pt}.py', s), secoes))
            y = list(executor.map(lambda s: numeros(en/f'{prog_en}.py', s), secoes.values()))
        total += sum(map(len, x))
        for s, u, v in zip(secoes, x, y):
            if u != v:
                falhas += 1
                print(f'Volume {vol}, {prog_pt} {s}: números diferentes / different numbers')
    print(f'Volume {vol}: {total} números comparados / numbers compared')
print('FALHOU / FAILED' if falhas else 'ok')
sys.exit(1 if falhas else 0)
