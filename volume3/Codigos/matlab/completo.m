function x = completo(niveis, b, k, nu, omega)
% Multigrid completo, com k ciclos V(nu,nu) em cada nível.
  A = niveis{1,1}; P = niveis{1,2};
  if isempty(P), x = A\b; return, end
  x = P*completo(niveis(2:end,:), P'*b, k, nu, omega);
  for i = 1:k, x = ciclo(niveis, b, x, nu, 1, omega); end
end
