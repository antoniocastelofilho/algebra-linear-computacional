"""Executa os testes dos códigos da coleção.

Uso: python3 testa_tudo.py [1 2 3 4 en]
en: os códigos da edição em inglês / the English edition.
No Volume 1, refaz as tabelas e as figuras do livro. No Volume 4,
os testes pedem os programas de environment.yml; os que faltarem
são indicados. O teste com MPI é feito com um processo.
"""
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
TESTES = {'1': ['reproduz_tabelas'],
          '2': ['teste_volume2'],
          '3': ['teste_cap1', 'teste_cap2_3', 'teste_cap4_5', 'teste_cap6_7',
                'teste_cap8_9', 'teste_koyna', 'teste_cilindro'],
          '4': ['teste_vol4', 'teste_paralelo'],
          'en': ['volume1/reproduce_tables', 'volume2/test_volume2',
                 'volume3/test_chap1', 'volume3/test_chap2_3',
                 'volume3/test_chap4_5', 'volume3/test_chap6_7',
                 'volume3/test_chap8_9', 'volume3/test_koyna',
                 'volume3/test_cylinder', 'volume4/test_vol4',
                 'volume4/test_parallel']}
PEDEM = {'teste_vol4': ['numba', 'threadpoolctl', 'pyamg', 'sksparse', 'mumps'],
         'teste_paralelo': ['mpi4py', 'petsc4py', 'slepc4py']}
PEDEM['volume4/test_vol4'] = PEDEM['teste_vol4']
PEDEM['volume4/test_parallel'] = PEDEM['teste_paralelo']

falhas = 0
for vol in sys.argv[1:] or TESTES:
    for nome in TESTES[vol]:
        falta = [m for m in PEDEM.get(nome, []) if find_spec(m) is None]
        if falta:
            print(f'Volume {vol}, {nome}: não executado, falta {", ".join(falta)}')
            continue
        t = time.time()
        pasta = RAIZ/f'volume{vol}'/'Codigos'/'python'
        if vol == 'en':
            volume, nome = nome.split('/')
            pasta = RAIZ/'en'/volume/'Codes'/'python'
        r = subprocess.run([sys.executable, nome + '.py'], capture_output=True, text=True, cwd=pasta)
        print(f'Volume {vol}, {nome}: {"FALHOU" if r.returncode else "ok"} ({time.time() - t:.0f} s)', flush=True)
        if r.returncode:
            falhas += 1
            print(r.stderr[-2000:])
sys.exit(1 if falhas else 0)
