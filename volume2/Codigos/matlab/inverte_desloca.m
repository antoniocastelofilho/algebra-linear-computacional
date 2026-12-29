function [lam, X, nprod] = inverte_desloca(A, B, tau, p, m)
% p autovalores de A*x = lambda*B*x mais próximos de tau.
% A e B esparsas e simétricas; B positivo-definida.
  n = size(A,1);  G = chol(B, 'lower');
  [L, U, P, R] = lu(A - tau*B);     % P*(A-tau*B)*R = L*U
  f = @(y) G'*(R*(U\(L\(P*(G*y)))));
  b = ones(n,1);  tol = 1e-12;
  [mu, Y, nprod] = lanczos_reinicio(f, b, p, m, tol);
  lam = tau + 1 ./ mu;  X = G' \ Y;    % X'*B*X = I
end
