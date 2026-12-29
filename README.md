# Álgebra Linear Computacional: códigos

**Português** | [English](#english)

Códigos da coleção *Álgebra Linear Computacional*, de Antonio Castelo Filho.

| Pasta | Volume |
|---|---|
| [`volume1`](volume1) | Matrizes Especiais e Decomposições Matriciais |
| [`volume2`](volume2) | Autovalores e Valores Singulares |
| [`volume3`](volume3) | Métodos Iterativos |
| [`volume4`](volume4) | Softwares e Indicações de Uso |

Os códigos da edição em inglês estão na pasta [`en`](en), com a mesma divisão por volume.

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
python3 compara_edicoes.py     # compara as edições em português e em inglês
```

O último programa confere que cada função é a mesma nas duas línguas, a menos dos nomes, das descrições e dos
comentários, e que os programas que refazem as tabelas escrevem os mesmos números.

## Números diferentes dos do livro

Os últimos dígitos de um erro de arredondamento dependem do computador e da versão das bibliotecas. Os tempos do
Volume 4 dependem ainda mais. As conclusões do texto não devem mudar. Se mudarem, avise.

## Licença e citação

Os códigos podem ser usados livremente, nos termos da [licença MIT](LICENSE). A licença vale para os códigos, e
não para o texto dos livros. Para citar, veja [`CITATION.cff`](CITATION.cff).

---

## English

Codes of the collection *Computational Linear Algebra*, by Antonio Castelo Filho. The collection has an edition in
Portuguese and one in English, and this repository serves both. The codes of the English edition are in the folder
[`en`](en), with one folder for each volume, and their [index](en/INDEX.md) relates each code printed in the books to
its file.

| Folder | Volume |
|---|---|
| [`en/volume1`](en/volume1) | Special Matrices and Matrix Decompositions |
| [`en/volume2`](en/volume2) | Eigenvalues and Singular Values |
| [`en/volume3`](en/volume3) | Iterative Methods |
| [`en/volume4`](en/volume4) | Numerical Software in Practice |

In the first three volumes, the codes were written to be read alongside the text. They are short and do not compete
with professional libraries, which are the subject of Volume 4.

**Installation.** Download the folder (button *Code*, *Download ZIP*) or use git, and install three libraries. Python
3.10 or newer is required.

```
git clone https://github.com/antoniocastelofilho/algebra-linear-computacional
python3 -m pip install -r requirements.txt
```

Volume 4 also uses PETSc, SLEPc, MUMPS, and other programs. The simplest path is conda-forge:

```
conda env create -f environment.yml
conda activate alc
```

**Use.** Go to the folder of the codes of the volume and call Python:

```
cd en/volume1/Codes/python
python3
```

```python
import numpy as np
from special_matrices import *

A = np.array([[4., 1, 0], [1, 3, 1], [0, 1, 2]])
R = simple_cholesky(A)
```

**Tests.** In the main folder, `python3 testa_tudo.py en` recomputes the tables and figures of the English edition, and
`python3 compara_edicoes.py` checks that the two editions have the same functions, except for names, descriptions, and
comments, and give the same numbers.

The last digits of a rounding error depend on the computer and on the version of the libraries. The times of Volume 4
depend on them even more. The conclusions of the text should not change. If they do, let us know.

**License.** The codes can be used freely, under the terms of the [MIT license](LICENSE). The license covers the codes,
and not the text of the books. To cite them, see [`CITATION.cff`](CITATION.cff).
