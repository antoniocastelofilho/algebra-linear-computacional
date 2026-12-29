function c = estima_cond1(A, L, U, p)
% Estima kappa_1(A) a partir de A(p,:) = L*U, sem formar a
% inversa (método de Hager, com o teste de Higham).
  n = size(A,1);  x = ones(n,1) / n;  g = 0;
  for passo = 1:5                % A*y = x, com PA = LU
    y = subst_regressiva(U, subst_progressiva(L, x(p)));
    g = max(g, norm(y, 1));
    xi = sign(y);  xi(xi == 0) = 1;
    z = zeros(n,1);                                       % A'*z = xi
    z(p) = subst_regressiva(L', subst_progressiva(U', xi));
    [m, j] = max(abs(z));
    if m <= z' * x, break; end
    x = zeros(n,1);  x(j) = 1;                            % x = e_j
  end
  w = (-1).^(0:n-1)' .* (1 + (0:n-1)' / max(n-1, 1));
  y = subst_regressiva(U, subst_progressiva(L, w(p)));
  g = max(g, 2 * norm(y, 1) / (3*n));     % teste de Higham
  c = norm(A, 1) * g;
end
