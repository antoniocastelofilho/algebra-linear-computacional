function c = eliminacao_simbolica(A)
% c(k) = número de entradas não nulas, abaixo da diagonal,
% da coluna k do fator de Cholesky de A (só usa o padrão).
  S = full(A ~= 0);  n = size(S,1);  c = zeros(n,1);
  for k = 1:n
    v = k + find(S(k+1:n,k));          % vizinhos ainda ativos
    c(k) = length(v);
    S(v,v) = true;                     % ligados dois a dois
  end
end
