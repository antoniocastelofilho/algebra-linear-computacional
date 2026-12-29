# Álgebra Linear Computacional: códigos

Códigos da coleção *Álgebra Linear Computacional*, de Antonio Castelo Filho.

| Pasta | Volume |
|---|---|
| [`volume1`](volume1) | Matrizes Especiais e Decomposições Matriciais |
| [`volume2`](volume2) | Autovalores e Valores Singulares |
| [`volume3`](volume3) | Métodos Iterativos |
| [`volume4`](volume4) | Softwares e Indicações de Uso |

O [índice](INDICE.md) relaciona cada código impresso nos livros com o seu arquivo.

Nos três primeiros volumes, os códigos foram escritos para serem lidos ao lado do texto. São curtos e
não competem com as bibliotecas profissionais, que são o assunto do Volume 4.

## O que há em cada pasta

- `Codigos/python`: as funções do livro, uma por arquivo, com os programas que as testam e os que refazem
  os números, as tabelas e as figuras.
- `Codigos/matlab`: nos Volumes 1 a 3, as mesmas funções em MATLAB, testadas no GNU Octave.
- `Codigos/c`, `fortran`, `julia` e `trilinos`: só no Volume 4.
- `Figuras`: onde os programas gravam as figuras que refazem.

Cada volume tem um `README.md` com os seus programas.

## Instalação

Baixe a pasta (botão *Code*, *Download ZIP*) ou use o git:

```
git clone https://github.com/antoniocastelofilho/algebra-linear-computacional
```

Para os Volumes 1, 2 e 3 bastam o Python 3.10 ou mais novo e três bibliotecas:

```
python3 -m pip install -r requirements.txt
```

O Volume 4 usa também a PETSc, a SLEPc, o MUMPS e outros programas. O caminho mais simples é o conda-forge:

```
conda env create -f environment.yml
conda activate alc
```

## Uso

Entre na pasta dos códigos do volume e chame o Python:

```
cd volume1/Codigos/python
python3
```

```python
import numpy as np
from matrizes_especiais import *

A = np.array([[4., 1, 0], [1, 3, 1], [0, 1, 2]])
R = cholesky_simples(A)
```

Os módulos que reúnem as funções são `matrizes_especiais` (Volume 1), `matrizes_autovalores` (Volume 2) e
`metodos_iterativos` (Volume 3). Algumas funções têm o mesmo nome em mais de um volume. Por isso, trabalhe com
a pasta de um volume de cada vez.

## Testes

Na pasta principal,

```
python3 testa_tudo.py          # todos os volumes
python3 testa_tudo.py 2 3      # só os Volumes 2 e 3
```

## Números diferentes dos do livro

Os últimos dígitos de um erro de arredondamento dependem do computador e da versão das bibliotecas. Os tempos do
Volume 4 dependem ainda mais. As conclusões do texto não devem mudar. Se mudarem, avise.

## Licença e citação

Os códigos podem ser usados livremente, nos termos da [licença MIT](LICENSE). A licença vale para os códigos, e
não para o texto dos livros. Para citar, veja [`CITATION.cff`](CITATION.cff).
