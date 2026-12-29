function [A, num] = laplaciano_regiao(M, h)
% Matriz de -Laplaciano por diferenças finitas nos pontos
% interiores M(i,j) = true de uma malha de passo h.
% A borda de M deve ser false. num: numeração dos pontos.
  n = nnz(M);  num = zeros(size(M));  num(M) = 1:n;
  p = num(1:end-1,:);  q = num(2:end,:);     % vizinhos
  r = num(:,1:end-1);  s = num(:,2:end);
  i = [p(:); r(:)];  j = [q(:); s(:)];
  k = i > 0 & j > 0;
  W = sparse(i(k), j(k), 1, n, n);
  A = (4*speye(n) - W - W') / h^2;
end
