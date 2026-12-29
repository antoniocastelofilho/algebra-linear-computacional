function [v, alfa] = householder(x)
% Retorna v tal que H_v*x = alfa*e_1,
% onde H_v = I - 2*v*v'/(v'*v).
% Se x = 0, devolve v = 0 e alfa = 0: use H_v = I.
  sigma = -sign(x(1));  if sigma == 0, sigma = -1; end
  alfa  = sigma*norm(x);
  v     = x;  v(1) = x(1) - alfa;
end
