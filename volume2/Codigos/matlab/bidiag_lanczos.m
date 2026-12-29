function [d, f, U, V] = bidiag_lanczos(A, v, k)
% k passos: A*V = U*B, com B bidiagonal superior (d,f).
% f(k): fator do resíduo.
  [m, n] = size(A);  U = zeros(m,k);  V = zeros(n,k+1);
  d = zeros(k,1);  f = zeros(k,1);  V(:,1) = v / norm(v);
  for j = 1:k
    u = A*V(:,j);
    if j > 1, u = u - f(j-1)*U(:,j-1); end
    u = u - U(:,1:j-1)*(U(:,1:j-1)'*u);
    d(j) = norm(u);  U(:,j) = u / d(j);
    w = A'*U(:,j) - d(j)*V(:,j);
    w = w - V(:,1:j)*(V(:,1:j)'*w);
    f(j) = norm(w);  V(:,j+1) = w / f(j);
  end
end
