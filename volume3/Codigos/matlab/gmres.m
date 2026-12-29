function [x, normas] = gmres(prod, b, x, m, tol)
% GMRES com no máximo m passos: Arnoldi e rotações de Givens.
  r = b - prod(x); n = length(b);
  g = zeros(m+1,1); g(1) = norm(r); normas = g(1);
  Q = zeros(n,m+1); H = zeros(m+1,m); G = cell(m,1); k = 0;
  while k < m && normas(end) > tol*norm(b)
    k = k + 1; Q(:,k) = r/norm(r); r = prod(Q(:,k));
    for i = 1:k
      H(i,k) = Q(:,i)'*r; r = r - H(i,k)*Q(:,i);
    end
    H(k+1,k) = norm(r);
    for i = 1:k-1, H(i:i+1,k) = G{i}*H(i:i+1,k); end
    c = H(k:k+1,k)/norm(H(k:k+1,k));
    G{k} = [c(1) c(2); -c(2) c(1)];
    H(k:k+1,k) = G{k}*H(k:k+1,k); g(k:k+1) = G{k}*g(k:k+1);
    normas(end+1) = abs(g(k+1));
  end
  x = x + Q(:,1:k)*(H(1:k,1:k)\g(1:k));
end
