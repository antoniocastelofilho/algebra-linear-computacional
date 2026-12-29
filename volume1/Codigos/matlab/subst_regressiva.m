function x = subst_regressiva(U, b)
% Resolve U*x = b, com U triangular superior invertível.
  n = length(b);  x = b;
  for j = n:-1:1
    x(j) = x(j) / U(j,j);
    x(1:j-1) = x(1:j-1) - x(j) * U(1:j-1,j);
  end
end
