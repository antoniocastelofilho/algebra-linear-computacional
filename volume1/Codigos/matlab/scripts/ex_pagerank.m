% Exemplo de PageRank e Exercício do link 5 -> 4 (Capítulo 5).
addpath('..');
L = zeros(5);   % L(i,j) = 1 se j aponta para i
L(2,1) = 1; L(3,1) = 1; L(3,2) = 1; L(1,3) = 1;
L(1,4) = 1; L(3,4) = 1; L(5,4) = 1;
printf('alfa = 0,85: %s\n', mat2str(pagerank(L, 0.85)', 3));
printf('alfa = 0,5:  %s\n', mat2str(pagerank(L, 0.5)', 3));
L(4,5) = 1;
printf('com 5 -> 4:  %s\n', mat2str(pagerank(L, 0.85)', 3));
