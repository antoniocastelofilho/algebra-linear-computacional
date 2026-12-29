function [U, A] = poisson2d(f, n)
% Resolve -Laplaciano(u) = f em (0,1)^2, u = 0 na fronteira,
% por diferenças finitas numa malha n x n de pontos
% interiores.
  h = 1/(n+1);  t = (1:n)' * h;
  e = ones(n,1);
  T = spdiags([-e 2*e -e], -1:1, n, n);  % (-1, 2, -1)
  I = speye(n);
  A = (kron(I, T) + kron(T, I)) / h^2;   % ordem natural
  [X, Y] = ndgrid(t, t);      % x varia mais rápido, como u_{i,j}
  b = f(X(:), Y(:));
  G = chol(A, 'lower');                  % A = G*G'
  u = G' \ (G \ b);
  U = reshape(u, n, n);
end
