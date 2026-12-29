function x = refinamento(A, b, passos)
% Resolve A*x = b por PA = LU e aplica 'passos' passos
% de refinamento iterativo, reaproveitando L, U e p.
  [L, U, p] = lu_pivo(A);
  x = subst_regressiva(U, subst_progressiva(L, b(p)));
  for j = 1:passos
    r = b - A*x;                       % resíduo
    y = subst_progressiva(L, r(p));
    d = subst_regressiva(U, y);        % A*d = r
    x = x + d;
  end
end
