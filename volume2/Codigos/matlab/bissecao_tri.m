function x = bissecao_tri(a, b, k, tol)
% k-ésimo menor autovalor da matriz tridiagonal (a,b).
  r = abs([0; b(:)]) + abs([b(:); 0]);     % Gershgorin
  e = min(a(:) - r);  f = max(a(:) + r);
  while f - e > tol + 2*eps*max(abs(e), abs(f))
    x = (e + f)/2;
    if conta_menores(a, b, x) >= k, f = x; else, e = x; end
  end
  x = (e + f)/2;
end
