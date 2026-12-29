function G = chol_subtrai(G, x)
% Dado o fator de Cholesky G de A, devolve o de A - x*x',
% que deve ser positivo-definida.
  n = length(x);  p = subst_progressiva(G, x);
  if norm(p) >= 1
    error('A - x*x'' não é positivo-definida');
  end
  r = sqrt((1 - norm(p)) * (1 + norm(p)));  z = zeros(n,1);
  for k = n:-1:1
    [c, s] = rot_givens(r, p(k));  r = hypot(r, p(k));
    g = G(k:n,k);
    G(k:n,k) = c * g - s * z(k:n);     % rotação das colunas
    z(k:n)   = c * z(k:n) + s * g;     % de (G z); ao final, z = x
  end
end
