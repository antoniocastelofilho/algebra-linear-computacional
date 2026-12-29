# Índice dos códigos

Gerado a partir dos capítulos. O número é o da Lista de Códigos de cada volume.
A última coluna aponta a versão em MATLAB/Octave, quando existe.

## Volume 1: Matrizes Especiais e Decomposições Matriciais

### Impressos no livro

| Código | Descrição | Arquivo | MATLAB |
|---|---|---|---|
| 2.1 | Matriz de Gauss que zera a coluna $k$ de $A$ abaixo da diagonal | [mat_gauss.py](volume1/Codigos/python/mat_gauss.py) | [mat_gauss.m](volume1/Codigos/matlab/mat_gauss.m) |
| 2.2 | Vetor de Householder que leva $x$ a um múltiplo de $e_1$ | [householder.py](volume1/Codigos/python/householder.py) | [householder.m](volume1/Codigos/matlab/householder.m) |
| 2.3 | Parâmetros da rotação de Givens que zera $x_j$ usando $x_i$ | [rot_givens.py](volume1/Codigos/python/rot_givens.py) | [rot_givens.m](volume1/Codigos/matlab/rot_givens.m) |
| 3.1 | Decomposição $A=LU$ sem pivoteamento, sobrescrevendo uma cópia de $A$ | [lu_simples.py](volume1/Codigos/python/lu_simples.py) | [lu_simples.m](volume1/Codigos/matlab/lu_simples.m) |
| 3.2 | Decomposição $PA=LU$ com pivoteamento parcial | [lu_pivo.py](volume1/Codigos/python/lu_pivo.py) | [lu_pivo.m](volume1/Codigos/matlab/lu_pivo.m) |
| 3.3 | Fator de Cholesky $G$, com $A=GG^T$ | [cholesky_simples.py](volume1/Codigos/python/cholesky_simples.py) | [cholesky_simples.m](volume1/Codigos/matlab/cholesky_simples.m) |
| 3.4 | Decomposição $QR$ por reflexões de Householder | [qr_householder.py](volume1/Codigos/python/qr_householder.py) | [qr_householder.m](volume1/Codigos/matlab/qr_householder.m) |
| 3.5 | Decomposição $QR$ por rotações de Givens | [qr_givens.py](volume1/Codigos/python/qr_givens.py) | [qr_givens.m](volume1/Codigos/matlab/qr_givens.m) |
| 4.1 | Substituição progressiva orientada por colunas | [subst_progressiva.py](volume1/Codigos/python/subst_progressiva.py) | [subst_progressiva.m](volume1/Codigos/matlab/subst_progressiva.m) |
| 4.2 | Substituição regressiva orientada por colunas | [subst_regressiva.py](volume1/Codigos/python/subst_regressiva.py) | [subst_regressiva.m](volume1/Codigos/matlab/subst_regressiva.m) |
| 4.3 | Solução de $Ax=b$ por $PA=LU$ | [resolve_plu.py](volume1/Codigos/python/resolve_plu.py) | [resolve_plu.m](volume1/Codigos/matlab/resolve_plu.m) |
| 4.4 | Refinamento iterativo com os fatores de $PA=LU$ | [refinamento.py](volume1/Codigos/python/refinamento.py) | [refinamento.m](volume1/Codigos/matlab/refinamento.m) |
| 4.5 | Equilíbrio das linhas com potências de $2$ | [equilibra.py](volume1/Codigos/python/equilibra.py) | [equilibra.m](volume1/Codigos/matlab/equilibra.m) |
| 4.6 | Estimativa de $\kappa_1(A)$ a partir de $PA=LU$ | [estima_cond1.py](volume1/Codigos/python/estima_cond1.py) | [estima_cond1.m](volume1/Codigos/matlab/estima_cond1.m) |
| 4.7 | Solução de $(A+uv^T)x=b$ pela fórmula de Sherman-Morrison | [sherman_morrison.py](volume1/Codigos/python/sherman_morrison.py) | [sherman_morrison.m](volume1/Codigos/matlab/sherman_morrison.m) |
| 4.8 | Decomposição $PAP^T=LDL^T$ com a estratégia de Bunch-Kaufman | [ldlt_bk.py](volume1/Codigos/python/ldlt_bk.py) | [ldlt_bk.m](volume1/Codigos/matlab/ldlt_bk.m) |
| 4.9 | Solução de $Ax=b$ por $PAP^T=LDL^T$ | [resolve_ldlt.py](volume1/Codigos/python/resolve_ldlt.py) | [resolve_ldlt.m](volume1/Codigos/matlab/resolve_ldlt.m) |
| 4.10 | Mínimos quadrados por Householder, sem formar $Q$ | [mq_householder.py](volume1/Codigos/python/mq_householder.py) | [mq_householder.m](volume1/Codigos/matlab/mq_householder.m) |
| 4.11 | Gram-Schmidt clássico e modificado | [gram_schmidt.py](volume1/Codigos/python/gram_schmidt.py) | [gram_schmidt.m](volume1/Codigos/matlab/gram_schmidt.m) |
| 4.12 | Atualização de posto $1$ da decomposição $QR$ | [qr_posto1.py](volume1/Codigos/python/qr_posto1.py) | [qr_posto1.m](volume1/Codigos/matlab/qr_posto1.m) |
| 4.13 | Fator de Cholesky de $A+xx^T$ | [chol_soma.py](volume1/Codigos/python/chol_soma.py) | [chol_soma.m](volume1/Codigos/matlab/chol_soma.m) |
| 4.14 | Fator de Cholesky de $A-xx^T$ | [chol_subtrai.py](volume1/Codigos/python/chol_subtrai.py) | [chol_subtrai.m](volume1/Codigos/matlab/chol_subtrai.m) |
| 4.15 | Solução de norma mínima de um sistema com $m\le n$ | [norma_minima.py](volume1/Codigos/python/norma_minima.py) | [norma_minima.m](volume1/Codigos/matlab/norma_minima.m) |
| 4.16 | Decomposição $QR$ com pivoteamento de colunas | [qr_pivo_colunas.py](volume1/Codigos/python/qr_pivo_colunas.py) | [qr_pivo_colunas.m](volume1/Codigos/matlab/qr_pivo_colunas.m) |
| 4.17 | Mínimos quadrados com restrições de igualdade | [mq_restricoes.py](volume1/Codigos/python/mq_restricoes.py) | [mq_restricoes.m](volume1/Codigos/matlab/mq_restricoes.m) |
| 4.18 | Regularização de Tikhonov por mínimos quadrados | [tikhonov.py](volume1/Codigos/python/tikhonov.py) | [tikhonov.m](volume1/Codigos/matlab/tikhonov.m) |
| 4.19 | Algoritmo de Thomas para sistemas tridiagonais | [thomas.py](volume1/Codigos/python/thomas.py) | [thomas.m](volume1/Codigos/matlab/thomas.m) |
| 4.20 | Transformada rápida de Fourier, com $n$ potência de $2$ | [fft_recursiva.py](volume1/Codigos/python/fft_recursiva.py) | [fft_recursiva.m](volume1/Codigos/matlab/fft_recursiva.m) |
| 4.21 | Sistema circulante por três transformadas | [resolve_circulante.py](volume1/Codigos/python/resolve_circulante.py) | [resolve_circulante.m](volume1/Codigos/matlab/resolve_circulante.m) |
| 4.22 | Algoritmo de Levinson | [levinson_toeplitz.py](volume1/Codigos/python/levinson_toeplitz.py) | [levinson_toeplitz.m](volume1/Codigos/matlab/levinson_toeplitz.m) |
| 4.23 | Eliminação simbólica | [eliminacao_simbolica.py](volume1/Codigos/python/eliminacao_simbolica.py) | [eliminacao_simbolica.m](volume1/Codigos/matlab/eliminacao_simbolica.m) |
| 4.24 | Ordenação de grau mínimo | [grau_minimo.py](volume1/Codigos/python/grau_minimo.py) | [grau_minimo.m](volume1/Codigos/matlab/grau_minimo.m) |
| 4.25 | Dissecção aninhada de uma malha retangular | [dissecao_aninhada.py](volume1/Codigos/python/dissecao_aninhada.py) | [dissecao_aninhada.m](volume1/Codigos/matlab/dissecao_aninhada.m) |
| 5.1 | Transformação afim em coordenadas homogêneas | [homogenea.py](volume1/Codigos/python/homogenea.py) | [homogenea.m](volume1/Codigos/matlab/homogenea.m) |
| 5.2 | Ajuste polinomial por mínimos quadrados | [ajuste_polinomial.py](volume1/Codigos/python/ajuste_polinomial.py) | [ajuste_polinomial.m](volume1/Codigos/matlab/ajuste_polinomial.m) |
| 5.3 | Equação de Poisson no quadrado por diferenças finitas | [poisson2d.py](volume1/Codigos/python/poisson2d.py) | [poisson2d.m](volume1/Codigos/matlab/poisson2d.m) |
| 5.4 | Transformada de senos pela FFT | [transf_senos.py](volume1/Codigos/python/transf_senos.py) | [transf_senos.m](volume1/Codigos/matlab/transf_senos.m) |
| 5.5 | Solução rápida da equação de Poisson | [poisson_rapida.py](volume1/Codigos/python/poisson_rapida.py) | [poisson_rapida.m](volume1/Codigos/matlab/poisson_rapida.m) |
| 5.6 | Correntes e potenciais de uma rede elétrica | [rede_eletrica.py](volume1/Codigos/python/rede_eletrica.py) | [rede_eletrica.m](volume1/Codigos/matlab/rede_eletrica.m) |
| 5.7 | Melhor aproximação de posto $k$ pela SVD truncada | [aproximacao_posto.py](volume1/Codigos/python/aproximacao_posto.py) | [aproximacao_posto.m](volume1/Codigos/matlab/aproximacao_posto.m) |
| 5.8 | Restauração de imagem por Tikhonov e transformadas | [restaura_imagem.py](volume1/Codigos/python/restaura_imagem.py) | [restaura_imagem.m](volume1/Codigos/matlab/restaura_imagem.m) |
| 5.9 | PageRank por solução de um sistema linear | [pagerank.py](volume1/Codigos/python/pagerank.py) | [pagerank.m](volume1/Codigos/matlab/pagerank.m) |
| 5.10 | Matriz de rigidez de um triângulo elástico | [triangulo_elastico.py](volume1/Codigos/python/triangulo_elastico.py) | [triangulo_elastico.m](volume1/Codigos/matlab/triangulo_elastico.m) |
| 5.11 | Montagem da matriz de rigidez | [monta_rigidez.py](volume1/Codigos/python/monta_rigidez.py) | [monta_rigidez.m](volume1/Codigos/matlab/monta_rigidez.m) |
| 5.12 | Solução com a base fixa e vários carregamentos | [resolve_apoiado.py](volume1/Codigos/python/resolve_apoiado.py) | [resolve_apoiado.m](volume1/Codigos/matlab/resolve_apoiado.m) |

### Só no repositório

| Arquivo | O que faz |
|---|---|
| [forcas_barragem.py](volume1/Codigos/python/forcas_barragem.py) | Forças nos pontos da malha: peso próprio, em kN/m\^3, e pressão da água na face x = 0, com nível h, em metros |
| [malha_barragem.py](volume1/Codigos/python/malha_barragem.py) | Malha da seção de Koyna: 3n camadas de n quadriláteros, cada um dividido em dois triângulos |
| [matrizes_especiais.py](volume1/Codigos/python/matrizes_especiais.py) | Reúne as funções do volume 1, uma por arquivo nesta pasta |
| [reproduz_tabelas.py](volume1/Codigos/python/reproduz_tabelas.py) | Refaz os números, as tabelas e as figuras calculadas dos Capítulos 4 e 5 com os códigos do livro |

## Volume 2: Autovalores e Valores Singulares

### Impressos no livro

| Código | Descrição | Arquivo | MATLAB |
|---|---|---|---|
| 1.1 | Semelhança elementar de soma, com acumulação em $S$ | [sem_soma.py](volume2/Codigos/python/sem_soma.py) | [sem_soma.m](volume2/Codigos/matlab/sem_soma.m) |
| 1.2 | Separação dos autovalores de uma matriz triangular | [separa_triangular.py](volume2/Codigos/python/separa_triangular.py) | [separa_triangular.m](volume2/Codigos/matlab/separa_triangular.m) |
| 1.3 | Redução à forma de Hessenberg por matrizes de Gauss | [hess_gauss.py](volume2/Codigos/python/hess_gauss.py) | [hess_gauss.m](volume2/Codigos/matlab/hess_gauss.m) |
| 1.4 | Equação de Sylvester com matrizes triangulares | [sylvester_tri.py](volume2/Codigos/python/sylvester_tri.py) | [sylvester_tri.m](volume2/Codigos/matlab/sylvester_tri.m) |
| 1.5 | Matriz companheira | [companheira.py](volume2/Codigos/python/companheira.py) | [companheira.m](volume2/Codigos/matlab/companheira.m) |
| 1.6 | Forma de Jordan de uma matriz estritamente triangular | [jordan_nilpotente.py](volume2/Codigos/python/jordan_nilpotente.py) | [jordan_nilpotente.m](volume2/Codigos/matlab/jordan_nilpotente.m) |
| 2.1 | Discos de Gershgorin | [gershgorin.py](volume2/Codigos/python/gershgorin.py) | [gershgorin.m](volume2/Codigos/matlab/gershgorin.m) |
| 2.2 | Números de condição dos autovalores | [cond_autovalores.py](volume2/Codigos/python/cond_autovalores.py) | [cond_autovalores.m](volume2/Codigos/matlab/cond_autovalores.m) |
| 3.1 | Método da potência | [potencia.py](volume2/Codigos/python/potencia.py) | [potencia.m](volume2/Codigos/matlab/potencia.m) |
| 3.2 | Iteração inversa com translação fixa | [iter_inversa.py](volume2/Codigos/python/iter_inversa.py) | [iter_inversa.m](volume2/Codigos/matlab/iter_inversa.m) |
| 3.3 | Iteração com o quociente de Rayleigh | [iter_rayleigh.py](volume2/Codigos/python/iter_rayleigh.py) | [iter_rayleigh.m](volume2/Codigos/matlab/iter_rayleigh.m) |
| 3.4 | Deflação por uma reflexão de Householder | [deflacao_hous.py](volume2/Codigos/python/deflacao_hous.py) | [deflacao_hous.m](volume2/Codigos/matlab/deflacao_hous.m) |
| 3.5 | Iteração de subespaços | [iter_subespacos.py](volume2/Codigos/python/iter_subespacos.py) | [iter_subespacos.m](volume2/Codigos/matlab/iter_subespacos.m) |
| 4.1 | Semelhança por uma reflexão de Householder | [semel_hous.py](volume2/Codigos/python/semel_hous.py) | [semel_hous.m](volume2/Codigos/matlab/semel_hous.m) |
| 4.2 | Redução à forma de Hessenberg por reflexões de Householder | [hess_hous.py](volume2/Codigos/python/hess_hous.py) | [hess_hous.m](volume2/Codigos/matlab/hess_hous.m) |
| 4.3 | Um passo do algoritmo $QR$ com translação explícita | [qr_translacao.py](volume2/Codigos/python/qr_translacao.py) | [qr_translacao.m](volume2/Codigos/matlab/qr_translacao.m) |
| 4.4 | Passo duplo implícito de Francis | [passo_francis.py](volume2/Codigos/python/passo_francis.py) | [passo_francis.m](volume2/Codigos/matlab/passo_francis.m) |
| 4.5 | Separação de um bloco de ordem 2 com autovalores reais | [separa_bloco2.py](volume2/Codigos/python/separa_bloco2.py) | [separa_bloco2.m](volume2/Codigos/matlab/separa_bloco2.m) |
| 4.6 | Forma de Schur real pelo algoritmo de Francis | [schur_francis.py](volume2/Codigos/python/schur_francis.py) | [schur_francis.m](volume2/Codigos/matlab/schur_francis.m) |
| 4.7 | Autovetores de uma matriz triangular superior | [autovetores_tri.py](volume2/Codigos/python/autovetores_tri.py) | [autovetores_tri.m](volume2/Codigos/matlab/autovetores_tri.m) |
| 4.8 | Matriz unitária de ordem 2 que anula a segunda coordenada | [rot_c.py](volume2/Codigos/python/rot_c.py) | [rot_c.m](volume2/Codigos/matlab/rot_c.m) |
| 4.9 | Da forma de Schur real à complexa | [schur_complexa.py](volume2/Codigos/python/schur_complexa.py) | [schur_complexa.m](volume2/Codigos/matlab/schur_complexa.m) |
| 4.10 | Troca de dois autovalores vizinhos na forma de Schur | [troca_schur.py](volume2/Codigos/python/troca_schur.py) | [troca_schur.m](volume2/Codigos/matlab/troca_schur.m) |
| 4.11 | Balanceamento por escalas com potências de 2 | [balanceia.py](volume2/Codigos/python/balanceia.py) | [balanceia.m](volume2/Codigos/matlab/balanceia.m) |
| 5.1 | Redução de uma matriz simétrica à forma tridiagonal | [tridiag_hous.py](volume2/Codigos/python/tridiag_hous.py) | [tridiag_hous.m](volume2/Codigos/matlab/tridiag_hous.m) |
| 5.2 | Algoritmo $QR$ tridiagonal com translação de Wilkinson | [qr_tridiag.py](volume2/Codigos/python/qr_tridiag.py) | [qr_tridiag.m](volume2/Codigos/matlab/qr_tridiag.m) |
| 5.3 | Método cíclico de Jacobi | [jacobi_sim.py](volume2/Codigos/python/jacobi_sim.py) | [jacobi_sim.m](volume2/Codigos/matlab/jacobi_sim.m) |
| 5.4 | Contagem de autovalores pelos sinais dos pivôs | [conta_menores.py](volume2/Codigos/python/conta_menores.py) | [conta_menores.m](volume2/Codigos/matlab/conta_menores.m) |
| 5.5 | Cálculo de um autovalor por bisseção | [bissecao_tri.py](volume2/Codigos/python/bissecao_tri.py) | [bissecao_tri.m](volume2/Codigos/matlab/bissecao_tri.m) |
| 5.6 | Autovalores e autovetores de uma matriz diagonal mais uma de posto 1 | [posto1_diag.py](volume2/Codigos/python/posto1_diag.py) | [posto1_diag.m](volume2/Codigos/matlab/posto1_diag.m) |
| 5.7 | Dividir e conquistar para matrizes tridiagonais | [dividir_conquistar.py](volume2/Codigos/python/dividir_conquistar.py) | [dividir_conquistar.m](volume2/Codigos/matlab/dividir_conquistar.m) |
| 6.1 | Redução à forma bidiagonal | [bidiag_hous.py](volume2/Codigos/python/bidiag_hous.py) | [bidiag_hous.m](volume2/Codigos/matlab/bidiag_hous.m) |
| 6.2 | SVD pelo algoritmo de Golub-Kahan | [svd_golub_kahan.py](volume2/Codigos/python/svd_golub_kahan.py) | [svd_golub_kahan.m](volume2/Codigos/matlab/svd_golub_kahan.m) |
| 6.3 | SVD pelo método de Jacobi unilateral | [svd_jacobi.py](volume2/Codigos/python/svd_jacobi.py) | [svd_jacobi.m](volume2/Codigos/matlab/svd_jacobi.m) |
| 6.4 | Problema simétrico generalizado, por Cholesky | [simetrico_gen.py](volume2/Codigos/python/simetrico_gen.py) | [simetrico_gen.m](volume2/Codigos/matlab/simetrico_gen.m) |
| 6.5 | Redução à forma Hessenberg-triangular | [hess_tri.py](volume2/Codigos/python/hess_tri.py) | [hess_tri.m](volume2/Codigos/matlab/hess_tri.m) |
| 6.6 | Algoritmo $QZ$ com translação simples, em aritmética complexa | [qz_simples.py](volume2/Codigos/python/qz_simples.py) | [qz_simples.m](volume2/Codigos/matlab/qz_simples.m) |
| 7.1 | Método de Arnoldi | [arnoldi.py](volume2/Codigos/python/arnoldi.py) | [arnoldi.m](volume2/Codigos/matlab/arnoldi.m) |
| 7.2 | Método de Lanczos, com reortogonalização opcional | [lanczos.py](volume2/Codigos/python/lanczos.py) | [lanczos.m](volume2/Codigos/matlab/lanczos.m) |
| 7.3 | Lanczos com reinício | [lanczos_reinicio.py](volume2/Codigos/python/lanczos_reinicio.py) | [lanczos_reinicio.m](volume2/Codigos/matlab/lanczos_reinicio.m) |
| 7.4 | Autovalores próximos de uma translação | [inverte_desloca.py](volume2/Codigos/python/inverte_desloca.py) | [inverte_desloca.m](volume2/Codigos/matlab/inverte_desloca.m) |
| 7.5 | Bidiagonalização de Lanczos | [bidiag_lanczos.py](volume2/Codigos/python/bidiag_lanczos.py) | [bidiag_lanczos.m](volume2/Codigos/matlab/bidiag_lanczos.m) |
| 8.1 | Exponencial de uma matriz por escala e Padé | [expm_pade.py](volume2/Codigos/python/expm_pade.py) | [expm_pade.m](volume2/Codigos/matlab/expm_pade.m) |
| 8.2 | Laplaciano discreto em uma região qualquer | [laplaciano_regiao.py](volume2/Codigos/python/laplaciano_regiao.py) | [laplaciano_regiao.m](volume2/Codigos/matlab/laplaciano_regiao.m) |
| 8.3 | PageRank pelo método da potência | [pagerank_potencia.py](volume2/Codigos/python/pagerank_potencia.py) | [pagerank_potencia.m](volume2/Codigos/matlab/pagerank_potencia.m) |
| 8.4 | Vetor de Fiedler | [fiedler.py](volume2/Codigos/python/fiedler.py) | [fiedler.m](volume2/Codigos/matlab/fiedler.m) |
| 8.5 | Matriz de massa de uma malha, guardada como vetor | [massa_malha.py](volume2/Codigos/python/massa_malha.py) | [massa_malha.m](volume2/Codigos/matlab/massa_malha.m) |
| 8.6 | Deslocamentos máximos de cada modo | [resposta_espectral.py](volume2/Codigos/python/resposta_espectral.py) | [resposta_espectral.m](volume2/Codigos/matlab/resposta_espectral.m) |

### Só no repositório

| Arquivo | O que faz |
|---|---|
| [exemplos_volume2.py](volume2/Codigos/python/exemplos_volume2.py) | Refaz os números dos exemplos do volume 2 |
| [figuras.py](volume2/Codigos/python/figuras.py) | Gera as figuras numéricas do volume 2 (NumPy, SciPy e Matplotlib) |
| [forcas_barragem.py](volume2/Codigos/python/forcas_barragem.py) | Forças nos pontos da malha: peso próprio, em kN/m\^3, e pressão da água na face x = 0, com nível h, em metros |
| [householder.py](volume2/Codigos/python/householder.py) | Devolve v e alfa tais que H\_v x = alfa e\_1, com H\_v = I - 2 v v\^T / (v\^T v) |
| [koyna_volume2.py](volume2/Codigos/python/koyna_volume2.py) | Barragem de Koyna, Seção 8.6: refaz os números e as figuras |
| [malha_barragem.py](volume2/Codigos/python/malha_barragem.py) | Malha da seção de Koyna: 3n camadas de n quadriláteros, cada um dividido em dois triângulos |
| [matrizes_autovalores.py](volume2/Codigos/python/matrizes_autovalores.py) | Reúne os códigos do volume 2 |
| [monta_rigidez.py](volume2/Codigos/python/monta_rigidez.py) | Matriz de rigidez K, soma das rigidezes K\_e dos triângulos T, com vértices nas linhas de P |
| [resolve_apoiado.py](volume2/Codigos/python/resolve_apoiado.py) | Resolve K U = F, com as m primeiras incógnitas nulas, por Cholesky em banda |
| [rot_givens.py](volume2/Codigos/python/rot_givens.py) | Devolve c e s da rotação que leva (xi, xj) a (r, 0), com r >= 0 |
| [tensoes_malha.py](volume2/Codigos/python/tensoes_malha.py) | Tensões nos triângulos T, com C a matriz de Hooke |
| [teste_volume2.py](volume2/Codigos/python/teste_volume2.py) | Testa os códigos do volume 2 |
| [triangulo_elastico.py](volume2/Codigos/python/triangulo_elastico.py) | Rigidez K\_e = a B\^T C B de um triângulo elástico de espessura 1, com vértices nas linhas de X |

## Volume 3: Métodos Iterativos

### Impressos no livro

| Código | Descrição | Arquivo | MATLAB |
|---|---|---|---|
| 1.1 | De uma matriz cheia para o formato CSR | [monta_csr.py](volume3/Codigos/python/monta_csr.py) | [monta_csr.m](volume3/Codigos/matlab/monta_csr.m) |
| 1.2 | Produto $Ax$ no formato CSR | [prod_csr.py](volume3/Codigos/python/prod_csr.py) | [prod_csr.m](volume3/Codigos/matlab/prod_csr.m) |
| 1.3 | Produto pela matriz de Poisson, sem a matriz | [prod_poisson3d.py](volume3/Codigos/python/prod_poisson3d.py) | [prod_poisson3d.m](volume3/Codigos/matlab/prod_poisson3d.m) |
| 1.4 | Relaxação das coordenadas em uma ordem dada | [relaxa.py](volume3/Codigos/python/relaxa.py) | [relaxa.m](volume3/Codigos/matlab/relaxa.m) |
| 1.5 | A fórmula da correção | [corrige.py](volume3/Codigos/python/corrige.py) | [corrige.m](volume3/Codigos/matlab/corrige.m) |
| 2.1 | Uma varredura de SOR | [sor.py](volume3/Codigos/python/sor.py) | [sor.m](volume3/Codigos/matlab/sor.m) |
| 2.2 | Método de Kaczmarz | [kaczmarz.py](volume3/Codigos/python/kaczmarz.py) | [kaczmarz.m](volume3/Codigos/matlab/kaczmarz.m) |
| 2.3 | Aceleração de Chebyshev | [chebyshev.py](volume3/Codigos/python/chebyshev.py) | [chebyshev.m](volume3/Codigos/matlab/chebyshev.m) |
| 3.1 | Gradientes conjugados | [gradconj.py](volume3/Codigos/python/gradconj.py) | [gradconj.m](volume3/Codigos/matlab/gradconj.m) |
| 4.1 | GMRES, com Gram-Schmidt modificado e rotações de Givens | [gmres.py](volume3/Codigos/python/gmres.py) | [gmres.m](volume3/Codigos/matlab/gmres.m) |
| 4.2 | GMRES reiniciado | [gmres_m.py](volume3/Codigos/python/gmres_m.py) | [gmres_m.m](volume3/Codigos/matlab/gmres_m.m) |
| 4.3 | MINRES | [minres.py](volume3/Codigos/python/minres.py) | [minres.m](volume3/Codigos/matlab/minres.m) |
| 4.4 | BiCGSTAB | [bicgstab.py](volume3/Codigos/python/bicgstab.py) | [bicgstab.m](volume3/Codigos/matlab/bicgstab.m) |
| 5.1 | Gradientes conjugados precondicionados | [gradprec.py](volume3/Codigos/python/gradprec.py) | [gradprec.m](volume3/Codigos/matlab/gradprec.m) |
| 5.2 | Cholesky incompleta, sem preenchimento | [cholinc.py](volume3/Codigos/python/cholinc.py) | [cholinc.m](volume3/Codigos/matlab/cholinc.m) |
| 5.3 | Schwarz aditivo | [schwarz.py](volume3/Codigos/python/schwarz.py) | [schwarz.m](volume3/Codigos/matlab/schwarz.m) |
| 5.4 | GMRES flexível | [fgmres.py](volume3/Codigos/python/fgmres.py) | [fgmres.m](volume3/Codigos/matlab/fgmres.m) |
| 5.5 | MINRES precondicionado | [minres_prec.py](volume3/Codigos/python/minres_prec.py) | [minres_prec.m](volume3/Codigos/matlab/minres_prec.m) |
| 6.1 | Interpolação linear em qualquer dimensão | [interpola.py](volume3/Codigos/python/interpola.py) | [interpola.m](volume3/Codigos/matlab/interpola.m) |
| 6.2 | As matrizes de todos os níveis | [hierarquia.py](volume3/Codigos/python/hierarquia.py) | [hierarquia.m](volume3/Codigos/matlab/hierarquia.m) |
| 6.3 | Um ciclo do multigrid | [ciclo.py](volume3/Codigos/python/ciclo.py) | [ciclo.m](volume3/Codigos/matlab/ciclo.m) |
| 6.4 | Multigrid completo | [completo.py](volume3/Codigos/python/completo.py) | [completo.m](volume3/Codigos/matlab/completo.m) |
| 7.1 | Conexões fortes | [fortes.py](volume3/Codigos/python/fortes.py) | [fortes.m](volume3/Codigos/matlab/fortes.m) |
| 7.2 | A escolha dos pontos grossos | [grossos.py](volume3/Codigos/python/grossos.py) | [grossos.m](volume3/Codigos/matlab/grossos.m) |
| 7.3 | Interpolação clássica | [interp_rs.py](volume3/Codigos/python/interp_rs.py) | [interp_rs.m](volume3/Codigos/matlab/interp_rs.m) |
| 7.4 | Formação dos agregados | [agrega.py](volume3/Codigos/python/agrega.py) | [agrega.m](volume3/Codigos/matlab/agrega.m) |
| 7.5 | Interpolação por agregação suavizada | [interp_sa.py](volume3/Codigos/python/interp_sa.py) | [interp_sa.m](volume3/Codigos/matlab/interp_sa.m) |
| 8.1 | Gradientes conjugados para mínimos quadrados | [cgls.py](volume3/Codigos/python/cgls.py) | [cgls.m](volume3/Codigos/matlab/cgls.m) |
| 8.2 | LSQR | [lsqr.py](volume3/Codigos/python/lsqr.py) | [lsqr_gk.m](volume3/Codigos/matlab/lsqr_gk.m) |
| 8.3 | Iteração de Landweber | [landweber.py](volume3/Codigos/python/landweber.py) | [landweber.m](volume3/Codigos/matlab/landweber.m) |
| 9.1 | Equação do calor, com Euler implícito e gradientes conjugados | [calor.py](volume3/Codigos/python/calor.py) | [calor.m](volume3/Codigos/matlab/calor.m) |
| 9.2 | Matriz da tomografia | [tomografia.py](volume3/Codigos/python/tomografia.py) | [tomografia.m](volume3/Codigos/matlab/tomografia.m) |
| 9.3 | PageRank com Gauss-Seidel | [pagerank_gs.py](volume3/Codigos/python/pagerank_gs.py) | [pagerank_gs.m](volume3/Codigos/matlab/pagerank_gs.m) |
| 9.4 | Matrizes de rigidez dos tijolos | [tijolo_elastico.py](volume3/Codigos/python/tijolo_elastico.py) | [tijolo_elastico.m](volume3/Codigos/matlab/tijolo_elastico.m) |
| 9.5 | Agregação que reproduz os movimentos rígidos | [interp_rigida.py](volume3/Codigos/python/interp_rigida.py) | [interp_rigida.m](volume3/Codigos/matlab/interp_rigida.m) |
| 9.6 | Correções de Picard e de Newton | [newton_picard.py](volume3/Codigos/python/newton_picard.py) | [newton_picard.m](volume3/Codigos/matlab/newton_picard.m) |
| 9.7 | Precondicionador triangular por blocos | [prec_sela.py](volume3/Codigos/python/prec_sela.py) | [prec_sela.m](volume3/Codigos/matlab/prec_sela.m) |
| 9.8 | Complemento de Schur pelo comutador | [schur_lsc.py](volume3/Codigos/python/schur_lsc.py) | [schur_lsc.m](volume3/Codigos/matlab/schur_lsc.m) |

### Só no repositório

| Arquivo | O que faz |
|---|---|
| [cap1_exemplos.py](volume3/Codigos/python/cap1_exemplos.py) | Reproduz os números dos exemplos do capítulo 1 do volume 3 |
| [cap2_3_exemplos.py](volume3/Codigos/python/cap2_3_exemplos.py) | Reproduz os números dos capítulos 2 e 3 do volume 3 |
| [cap4_5_exemplos.py](volume3/Codigos/python/cap4_5_exemplos.py) | Reproduz os números dos capítulos 4 e 5 do volume 3 |
| [cap6_7_exemplos.py](volume3/Codigos/python/cap6_7_exemplos.py) | Reproduz os números dos capítulos 6 e 7 do volume 3 |
| [cap8_9_exemplos.py](volume3/Codigos/python/cap8_9_exemplos.py) | Reproduz os números e as figuras dos capítulos 8 e 9 do volume 3 |
| [cilindro_volume3.py](volume3/Codigos/python/cilindro_volume3.py) | Números e figuras do escoamento em torno do cilindro (Capítulo 9) |
| [escoamento_p2.py](volume3/Codigos/python/escoamento_p2.py) | Acrescenta os pontos médios dos lados: devolve os pontos X da velocidade e os seis de cada triângulo |
| [figuras.py](volume3/Codigos/python/figuras.py) | Calcula os dados das figuras dos capítulos 4 e 5 (pasta Figuras) |
| [forcas_koyna3d.py](volume3/Codigos/python/forcas_koyna3d.py) | Forças nos pontos da malha: peso do concreto, em kN/m\^3, e pressão da água na face x = 0, com nível h, em metros |
| [hierarquia_rigida.py](volume3/Codigos/python/hierarquia_rigida.py) | Níveis do multigrid, como em hierarquia, em que cada P reproduz as colunas de V no seu nível |
| [koyna_volume3.py](volume3/Codigos/python/koyna_volume3.py) | Números e figuras do estudo de caso da barragem de Koyna em 3D (Capítulo 9) |
| [malha_cilindro.py](volume3/Codigos/python/malha_cilindro.py) | Canal de 2,2 m por 0,41 m com um cilindro de raio 0,05 e centro (0,2, 0,2) |
| [malha_koyna3d.py](volume3/Codigos/python/malha_koyna3d.py) | Trecho de 100 m da barragem de Koyna sobre um bloco de rocha, em tijolos de lado próximo de 70/n |
| [maxdescida.py](volume3/Codigos/python/maxdescida.py) | Máxima descida para A x = b, com A positivo-definida e prod(r) = A r |
| [metodos_iterativos.py](volume3/Codigos/python/metodos_iterativos.py) | Reúne os códigos do volume 3 |
| [monta_tijolos.py](volume3/Codigos/python/monta_tijolos.py) | Matriz de rigidez K de uma malha de tijolos, com módulo de Young Y[e] |
| [poisson3d.py](volume3/Codigos/python/poisson3d.py) | Matriz de Poisson no cubo, sem o fator 1/h\^2: I x I x T + I x T x I + T x I x I (produtos de Kronecker) |
| [relaxa_maior.py](volume3/Codigos/python/relaxa_maior.py) | Relaxação com a escolha de Southwell: em cada passo, o maior r\_i\^2/a\_{i,i} |
| [rigidos.py](volume3/Codigos/python/rigidos.py) | Os seis movimentos rígidos dos pontos P, um por coluna: três translações e três rotações |
| [teste_cap1.py](volume3/Codigos/python/teste_cap1.py) | Testa os códigos do capítulo 1 |
| [teste_cap2_3.py](volume3/Codigos/python/teste_cap2_3.py) | Testa os códigos e os resultados dos capítulos 2 e 3 |
| [teste_cap4_5.py](volume3/Codigos/python/teste_cap4_5.py) | Testa os códigos e os resultados dos capítulos 4 e 5 |
| [teste_cap6_7.py](volume3/Codigos/python/teste_cap6_7.py) | Testa os códigos e os resultados dos capítulos 6 e 7 |
| [teste_cap8_9.py](volume3/Codigos/python/teste_cap8_9.py) | Testes dos códigos e das afirmações dos capítulos 8 e 9 do volume 3 |
| [teste_cilindro.py](volume3/Codigos/python/teste_cilindro.py) | Testes dos códigos do escoamento em torno do cilindro (Seção 9.7) |
| [teste_koyna.py](volume3/Codigos/python/teste_koyna.py) | Testes dos códigos da barragem em 3D (Seção 9.6) |

## Volume 4: Softwares e Indicações de Uso

### Impressos no livro

| Código | Descrição | Arquivo | MATLAB |
|---|---|---|---|
| 1.1 | Medida do tempo de uma função | [mede.py](volume4/Codigos/python/mede.py) |  |
| 1.2 | Conferência de uma solução | [confere.py](volume4/Codigos/python/confere.py) |  |
| 2.1 | Produto de matrizes em blocos | [produto_blocos.py](volume4/Codigos/python/produto_blocos.py) |  |
| 2.2 | Decomposição $PA=LU$ em blocos | [lu_blocos.py](volume4/Codigos/python/lu_blocos.py) |  |
| 3.1 | Sistema linear com a rotina especialista | [sistema_lapack.py](volume4/Codigos/python/sistema_lapack.py) |  |
| 3.2 | Um sistema de ordem $3$, em Fortran | [resolve.f90](volume4/Codigos/fortran/resolve.f90) |  |
| 3.3 | O mesmo sistema, em C | [resolve.c](volume4/Codigos/c/resolve.c) |  |
| 3.4 | O mesmo sistema, em C++, com a Eigen | [resolve_eigen.cpp](volume4/Codigos/c/resolve_eigen.cpp) |  |
| 3.5 | Sistema linear em precisão mista | [precisao_mista.py](volume4/Codigos/python/precisao_mista.py) |  |
| 4.1 | Substituição regressiva compilada pela Numba | [subst_compilada.py](volume4/Codigos/python/subst_compilada.py) |  |
| 5.1 | Montagem de uma matriz a partir das ligações | [monta_arestas.py](volume4/Codigos/python/monta_arestas.py) |  |
| 5.2 | Decomposição de uma matriz esparsa | [fatora_esparsa.py](volume4/Codigos/python/fatora_esparsa.py) |  |
| 6.1 | Gradientes conjugados com multigrid algébrico | [cg_amg.py](volume4/Codigos/python/cg_amg.py) |  |
| 6.2 | Contagem de autovalores pela inércia | [conta_autovalores.py](volume4/Codigos/python/conta_autovalores.py) |  |
| 7.1 | Um sistema resolvido pela PETSc | [resolve_petsc.py](volume4/Codigos/python/resolve_petsc.py) |  |
| 7.2 | Gradientes conjugados com a BoomerAMG | [resolve_hypre.c](volume4/Codigos/c/resolve_hypre.c) |  |
| 7.3 | Gradientes conjugados da Belos com o multigrid da MueLu | [resolve_muelu.cpp](volume4/Codigos/trilinos/resolve_muelu.cpp) |  |
| 7.4 | Autovalores próximos de um número, pela SLEPc | [autoval_slepc.py](volume4/Codigos/python/autoval_slepc.py) |  |
| 7.5 | Todos os autovalores de um intervalo, pela SLEPc | [fatia_slepc.py](volume4/Codigos/python/fatia_slepc.py) |  |
| 8.1 | Gradientes conjugados com MPI | [gc_paralelo.py](volume4/Codigos/python/gc_paralelo.py) |  |
| 8.2 | A matriz repartida entre os processos | [resolve_scalapack.f90](volume4/Codigos/fortran/resolve_scalapack.f90) |  |
| 8.3 | O mesmo programa no processador e na placa | [resolve_xp.py](volume4/Codigos/python/resolve_xp.py) |  |
| 9.1 | Decomposição esparsa, com tolerância na simetria | [fatora_melhor.py](volume4/Codigos/python/fatora_melhor.py) |  |
| 9.2 | Os seis movimentos rígidos | [rigidos.py](volume4/Codigos/python/rigidos.py) |  |
| 9.3 | Um sistema com blocos e movimentos rígidos, pela PETSc | [resolve_blocos.py](volume4/Codigos/python/resolve_blocos.py) |  |
| 9.4 | Bloco e movimentos rígidos na MueLu | [koyna_muelu.cpp](volume4/Codigos/trilinos/koyna_muelu.cpp) |  |
| 9.5 | SVD sorteada | [svd_sorteada.py](volume4/Codigos/python/svd_sorteada.py) |  |

### Só no repositório

| Arquivo | O que faz |
|---|---|
| [cap1_2_exemplos.py](volume4/Codigos/python/cap1_2_exemplos.py) | Reproduz os números dos capítulos 1 e 2 do volume 4 |
| [cap3_4_exemplos.py](volume4/Codigos/python/cap3_4_exemplos.py) | Reproduz os números dos capítulos 3 e 4 do volume 4 |
| [cap5_exemplos.py](volume4/Codigos/python/cap5_exemplos.py) | Reproduz os números do capítulo 5 do volume 4 |
| [cap6_exemplos.py](volume4/Codigos/python/cap6_exemplos.py) | Reproduz os números do capítulo 6 do volume 4 |
| [cap7_exemplos.py](volume4/Codigos/python/cap7_exemplos.py) | Reproduz os números da PETSc e da SLEPc no capítulo 7 |
| [cap7_slepc.py](volume4/Codigos/python/cap7_slepc.py) | Reproduz os números da SLEPc no capítulo 7 |
| [cap7_svd.py](volume4/Codigos/python/cap7_svd.py) | Os menores valores singulares pela SLEPc, capítulo 7 |
| [cap8_exemplos.py](volume4/Codigos/python/cap8_exemplos.py) | Refaz as medidas do capítulo 8 |
| [cap9_exemplos.py](volume4/Codigos/python/cap9_exemplos.py) | Refaz as medidas da segunda metade do capítulo 9 |
| [cap9_koyna.py](volume4/Codigos/python/cap9_koyna.py) | Medidas da barragem de Koyna, capítulo 9 |
| [cap9_modos.py](volume4/Codigos/python/cap9_modos.py) | Frequências da barragem de Koyna em 3D pela SLEPc |
| [figura_koyna.py](volume4/Codigos/python/figura_koyna.py) | Figura do capítulo 9: malha com n = 7 e os dois primeiros modos |
| [figuras_vol4.py](volume4/Codigos/python/figuras_vol4.py) | Figuras dos capítulos 2, 5 e 6 do volume 4 |
| [grava_matriz.py](volume4/Codigos/python/grava_matriz.py) | Grava a barragem de Koyna em um arquivo binário, para o programa em C++ |
| [malha_3d.py](volume4/Codigos/python/malha_3d.py) | Malha de hexaedros de um trecho de comprimento L da barragem de Koyna, sobre um bloco de rocha |
| [malha_cubo.py](volume4/Codigos/python/malha_cubo.py) | Matriz de -div(c grad u), sem o fator 1/h\^2, em uma malha com forma = (n1, n2) ou (n1, n2, n3) |
| [problema_koyna.py](volume4/Codigos/python/problema_koyna.py) | Sistema da barragem de Koyna em três dimensões |
| [rigidez_3d.py](volume4/Codigos/python/rigidez_3d.py) | Matrizes de rigidez e de massa de uma malha de hexaedros com 8 vértices |
| [teste_paralelo.py](volume4/Codigos/python/teste_paralelo.py) | Testes dos códigos dos capítulos 7 e 8 que usam MPI |
| [teste_vol4.py](volume4/Codigos/python/teste_vol4.py) | Testes dos códigos do volume 4, capítulos 1 a 6 |
