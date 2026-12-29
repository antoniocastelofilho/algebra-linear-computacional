function [z, v] = rede_eletrica(de, para, r, u, f)
% Correntes z e potenciais v de uma rede. O ramo j vai do
% nó de(j) ao nó para(j), com resistência r(j) e fonte u(j);
% f(i): corrente injetada no nó i. Terra: nó 0.
  m = length(de);  n = length(f);  B = zeros(m,n);
  for j = 1:m
    if de(j) > 0,   B(j,de(j)) = 1;    end
    if para(j) > 0, B(j,para(j)) = -1; end
  end
  x = resolve_ldlt([diag(r) B; B' zeros(n)], [u(:); f(:)]);
  z = x(1:m);  v = -x(m+1:m+n);
end
