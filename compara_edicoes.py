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
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
# volume: (programa em português, programa em inglês, seções dos dois)
PROGRAMAS = {1: ('reproduz_tabelas', 'reproduce_tables', {
    'hilbert': 'hilbert', 'condicao': 'conditioning',
    'indefinidas': 'indefinite', 'lauchli': 'lauchli',
    'sensibilidade': 'sensitivity', 'atualizacao': 'updating',
    'tikhonov': 'tikhonov', 'toeplitz': 'toeplitz',
    'ajuste': 'fitting', 'poisson': 'poisson',
    'preenchimento': 'fill_in', 'ordenacoes': 'orderings',
    'rede': 'network', 'imagem': 'image', 'pca': 'pca',
    'restauracao': 'restoration', 'pagerank': 'pagerank',
    'koyna': 'koyna'})}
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
     'triangulo_elastico': 'elastic_triangle'}}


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
                and ast.unparse(no.func) == 'warnings.warn'):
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
    r = subprocess.run([sys.executable, programa.name, secao],
                       capture_output=True, text=True, cwd=programa.parent)
    if r.returncode:
        raise SystemExit(f'{programa.name} {secao}:\n{r.stderr[-2000:]}')
    saida = re.sub(r'---.*', '', r.stdout)      # sem os títulos
    return re.findall(r'(?<![\w.])[-+]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?', saida)


falhas = 0
for vol, (prog_pt, prog_en, secoes) in PROGRAMAS.items():
    pt = RAIZ/f'volume{vol}/Codigos/python'
    en = RAIZ/f'en/volume{vol}/Codes/python'
    for a, b in NOMES[vol].items():
        if forma(pt/f'{a}.py') != forma(en/f'{b}.py'):
            falhas += 1
            print(f'Volume {vol}: {a}.py e {b}.py: diferentes / different')
    print(f'Volume {vol}: {len(NOMES[vol])} funções comparadas / functions compared')
    with ThreadPoolExecutor(2) as executor:
        x = list(executor.map(lambda s: numeros(pt/f'{prog_pt}.py', s), secoes))
        y = list(executor.map(lambda s: numeros(en/f'{prog_en}.py', s), secoes.values()))
    for s, u, v in zip(secoes, x, y):
        if u != v:
            falhas += 1
            print(f'Volume {vol}, {s}: números diferentes / different numbers')
    print(f'Volume {vol}: {sum(map(len, x))} números comparados / numbers compared')
print('FALHOU / FAILED' if falhas else 'ok')
sys.exit(1 if falhas else 0)
