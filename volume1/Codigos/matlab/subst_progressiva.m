function x = subst_progressiva(L, b)
% Resolve L*x = b, com L triangular inferior invertível.
% Por colunas: cada passo aplica uma matriz de Gauss a b.
  n = length(b);  x = b;
  for j = 1:n
    x(j) = x(j) / L(j,j);
    x(j+1:n) = x(j+1:n) - x(j) * L(j+1:n,j);
  end
end
