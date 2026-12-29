% Exemplos numéricos do Capítulo 6.
addpath('..');
e=1e-9; A=[1 1;e 0;0 e]; format long e
disp(sqrt(2+e^2)), disp(e)
[U,s,V]=svd_golub_kahan(A); disp(s'), disp(sqrt(abs(eig(A'*A)))')
format short
% Jacobi unilateral em matriz com colunas de tamanhos diferentes
B=[1 1 1;1 2 3;1 3 6;1 4 10]; A=B*diag([1e-10 1 1e-5]); format long e
[U,s,V]=svd_golub_kahan(A); disp(s'), [U,s]=svd_jacobi(A,1e-15); disp(s')
format short
% generalizado simétrico
K=[2 -1 0;-1 2 -1;0 -1 1]; M=diag([1 1 .5]); [l,X]=simetrico_gen(K,M); disp(l'), disp(X)
% QZ com autovalor infinito
A=[1 2 3;4 5 6;7 8 10]; B=[1 0 1;0 1 1;1 1 2]; [S,T]=qz_simples(A,B); disp(diag(S).'), disp(diag(T).'), disp(eig(A,B).')
