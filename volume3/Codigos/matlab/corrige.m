function [x, r] = corrige(A, x, r, W, Z)
% Corrige x na imagem de W, de modo que o novo resíduo
% satisfaça Z'*r = 0.  Entra e sai com r = b - A*x.
  V = A * W;
  y = (Z' * V) \ (Z' * r);
  x = x + W * y;
  r = r - V * y;
end
