% Figura da esparsidade da matriz de Poisson e dos fatores de
% Cholesky nas ordenações natural e symamd (Capítulo 5).
n = 20;  e = ones(n,1);
T = spdiags([-e 2*e -e], -1:1, n, n);  I = speye(n);
A = kron(I, T) + kron(T, I);
G1 = chol(A, 'lower');  p = symamd(A);  G2 = chol(A(p,p), 'lower');
subplot(1,3,1); spy(A);  title(sprintf('A: %d não nulas', nnz(A)));
subplot(1,3,2); spy(G1); title(sprintf('G natural: %d', nnz(G1)));
subplot(1,3,3); spy(G2); title(sprintf('G symamd: %d', nnz(G2)));
print('-dpng', '-r200', fullfile('..', '..', '..', 'Figuras', 'poisson_spy.png'));
