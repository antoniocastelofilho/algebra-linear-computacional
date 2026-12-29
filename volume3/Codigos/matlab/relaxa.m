function [x, r] = relaxa(A, x, r, ordem)
% Relaxação: zera uma coordenada do resíduo de cada vez,
% na ordem dada.  Entra e sai com r = b - A*x.
  for i = ordem
    t = r(i) / A(i,i);
    x(i) = x(i) + t;
    r = r - t * A(:,i);
    r(i) = 0;
  end
end
