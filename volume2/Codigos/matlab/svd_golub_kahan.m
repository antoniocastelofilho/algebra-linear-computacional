function [U, s, V, passos] = svd_golub_kahan(A)
% A = U(:,1:n)*diag(s)*V', com A m x n e m >= n.
  [d, f, U, V] = bidiag_hous(A);  q = length(d);
  passos = 0;  tol = eps * max(abs([d; f; realmin]));
  while q > 1
    p = q;
    while p > 1
      if abs(f(p-1)) <= eps*(abs(d(p-1)) + abs(d(p))) ...
          || abs(f(p-1)) <= tol*eps
        f(p-1) = 0;  break;
      end
      p = p - 1;
    end
    if p == q, q = q - 1;  continue; end
    passos = passos + 1;
    if min(abs(d(p:q))) <= tol        % translação nula
      x = d(p);  y = f(p);
    else                              % Wilkinson em B'*B
      g = 0;  if q-1 > p, g = f(q-2); end
      a1 = d(q-1)^2 + g^2;  a2 = d(q)^2 + f(q-1)^2;
      b = d(q-1)*f(q-1);  h = (a1 - a2)/2;
      sg = 1;  if h < 0, sg = -1; end
      tau = a2 - b^2/(h + sg*hypot(h, b));
      x = d(p) - tau/d(p);  y = f(p);
    end
    for k = p:q-1
      i = [k k+1];
      [c, s] = rot_givens(x, y);      % colunas k e k+1
      if k > p, f(k-1) = c*x + s*y; end
      t = -s*d(k) + c*f(k);  d(k) = c*d(k) + s*f(k);
      z = s*d(k+1);  w = c*d(k+1);
      V(:,i) = V(:,i) * [c -s; s c];
      [c, s] = rot_givens(d(k), z);   % linhas k e k+1
      d(k) = c*d(k) + s*z;
      f(k) = c*t + s*w;  d(k+1) = -s*t + c*w;
      if k < q-1
        x = f(k);  y = s*f(k+1);  f(k+1) = c*f(k+1);
      end
      U(:,i) = U(:,i) * [c -s; s c];
    end
  end
  j = find(d < 0);  d(j) = -d(j);  V(:,j) = -V(:,j);
  [s, j] = sort(d, 'descend');  V = V(:,j);
  U(:,1:length(d)) = U(:,j);
end
