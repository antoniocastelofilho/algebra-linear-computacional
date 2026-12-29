function G = chol_soma(G, x)
% Dado o fator de Cholesky G de A, devolve o de A + x*x'.
  n = length(x);
  for k = 1:n
    [c, s] = rot_givens(G(k,k), x(k));  g = G(k:n,k);
    G(k:n,k) = c * g + s * x(k:n);     % rotação das colunas
    x(k:n)   = c * x(k:n) - s * g;     % de (G x)
  end
end
