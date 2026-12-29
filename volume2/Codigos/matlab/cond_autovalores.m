function [lambda, kappa] = cond_autovalores(A)
% Autovalores simples de A e os seus números de condição.
  [S, L] = eig(A);  lambda = diag(L);
  Y = inv(S)';                 % autovetores da esquerda
  n = length(lambda);  kappa = zeros(n,1);
  for i = 1:n
    kappa(i) = norm(S(:,i)) * norm(Y(:,i));  % y'*x = 1
  end
end
