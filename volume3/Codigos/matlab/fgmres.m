function [x, normas] = fgmres(prod, resolve, b, m, tol)
% GMRES flexível, x_0 = 0: resolve(q,k) = M_k\q pode mudar com k.
  n = length(b); Q = zeros(n,m+1); Z = zeros(n,m); H = zeros(m+1,m);
  normas = norm(b);
  if normas == 0, x = 0*b; return, end
  Q(:,1) = b/normas; d = [normas; zeros(m,1)];
  for k = 1:m
    Z(:,k) = resolve(Q(:,k), k); r = prod(Z(:,k));
    for i = 1:k
      H(i,k) = Q(:,i)'*r; r = r - H(i,k)*Q(:,i);
    end
    H(k+1,k) = norm(r); K = H(1:k+1,1:k); y = K\d(1:k+1);
    normas(end+1) = norm(d(1:k+1) - K*y);
    if normas(end) <= tol*normas(1), break, end
    Q(:,k+1) = r/H(k+1,k);
  end
  x = Z(:,1:k)*y;
end
