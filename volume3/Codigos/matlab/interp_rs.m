function P = interp_rs(A, teta)
% Interpolação de Ruge-Stüben (direta).
  if nargin < 2, teta = 0.25; end
  n = size(A,1); S = fortes(A, teta); g = grossos(S);
  F = (S.*A)*spdiags(g,0,n,n); soma = full(sum(F,2));
  g(soma == 0 & g == 0) = 1; d = full(diag(A)); fora = full(sum(A,2)) - d;
  c = zeros(n,1); f = g == 0; c(f) = -fora(f)./(soma(f).*d(f));
  P = spdiags(c,0,n,n)*F + spdiags(g,0,n,n); P = P(:, g == 1);
end
