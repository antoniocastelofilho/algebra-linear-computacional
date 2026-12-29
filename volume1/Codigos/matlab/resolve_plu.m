function x = resolve_plu(A, b)
% Resolve A*x = b por PA = LU com pivoteamento parcial.
  [L, U, p] = lu_pivo(A);
  y = subst_progressiva(L, b(p));   % L*y = P*b
  x = subst_regressiva(U, y);       % U*x = y
end
