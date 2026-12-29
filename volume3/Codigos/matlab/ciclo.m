function x = ciclo(niveis, b, x, nu, gama, omega)
% Um ciclo V (gama = 1) ou W (gama = 2) do multigrid.
  A = niveis{1,1}; P = niveis{1,2};
  if isempty(P), x = A\b; return, end
  d = omega./full(diag(A));
  for i = 1:nu, x = x + d.*(b - A*x); end
  r = P'*(b - A*x); y = zeros(size(r));
  for i = 1:gama, y = ciclo(niveis(2:end,:), r, y, nu, gama, omega); end
  x = x + P*y;
  for i = 1:nu, x = x + d.*(b - A*x); end
end
