function [p, c, v] = monta_csr(A)
% Formato CSR: a linha i de A está em v(p(i):p(i+1)-1),
% nas colunas c(p(i):p(i+1)-1).
  [c, i, v] = find(A.');        % percorre A por linhas
  m = size(A,1);
  p = cumsum([1; accumarray(i(:), 1, [m 1])]);
end
