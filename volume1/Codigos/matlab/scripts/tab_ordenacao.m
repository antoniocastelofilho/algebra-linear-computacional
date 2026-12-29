% Preenchimento e custo de Cholesky na malha n x n para várias
% ordenações (Capítulo 4).
addpath('..');
nomes = {'natural', 'Cuthill-McKee', 'grau minimo', 'disseccao'};
for n = [15 31 63]
  e = ones(n,1);  T = spdiags([-e 2*e -e], -1:1, n, n);
  A = kron(speye(n), T) + kron(T, speye(n));
  ps = {1:n^2, symrcm(A), grau_minimo(A), ...
        dissecao_aninhada(reshape(1:n^2, n, n))};
  for i = 1:4
    p = ps{i};  c = eliminacao_simbolica(A(p,p));
    printf('n = %2d  %-14s  nnz(G) = %7d  flops = %10d\n', ...
           n, nomes{i}, sum(c + 1), sum((c + 1).^2));
  end
end
