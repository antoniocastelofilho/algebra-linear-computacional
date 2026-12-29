function [c, r] = gershgorin(A)
% Centros c e raios r dos discos de Gershgorin (por linhas).
  c = diag(A);
  r = sum(abs(A), 2) - abs(c);
end
