function x = resolve_ldlt(A, b)
% Resolve A*x = b, A simétrica, por PAP' = LDL'.
  [L, D, p] = ldlt_bk(A);
  n = length(b);  x = zeros(n,1);  k = 1;
  y = subst_progressiva(L, b(p));       % L*y = P*b
  while k <= n                          % D*z = y, por blocos
    K = k;
    if k < n && D(k+1,k) ~= 0, K = [k k+1]; end
    y(K) = D(K,K) \ y(K);  k = k + length(K);
  end
  x(p) = subst_regressiva(L', y);       % L'*w = z, x = P'*w
end
