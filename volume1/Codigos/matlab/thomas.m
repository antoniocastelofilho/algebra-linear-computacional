function x = thomas(a, d, c, b)
% Resolve T*x = b, T tridiagonal com subdiagonal a(2:n),
% diagonal d(1:n) e sobrediagonal c(1:n-1).
% Sem pivoteamento.
  n = length(d);
  for k = 1:n-1
    l = a(k+1) / d(k);              % multiplicador de L_k
    d(k+1) = d(k+1) - l * c(k);
    b(k+1) = b(k+1) - l * b(k);
  end
  x = b;  x(n) = b(n) / d(n);
  for k = n-1:-1:1
    x(k) = (b(k) - c(k) * x(k+1)) / d(k);
  end
end
