function [Q, R] = qr_householder(A)
  [m, n] = size(A);  Q = eye(m);  R = A;
  for k = 1:min(n, m-1)
    x = R(k:m,k);
    s = -sign(x(1));  if s == 0, s = -1; end
    v = x;  v(1) = x(1) - s*norm(x);
    if norm(v) > 0
      R(k:m,:) = R(k:m,:) - (2/(v'*v)) * v * (v'*R(k:m,:));
      Q(:,k:m) = Q(:,k:m) - (2/(v'*v)) * (Q(:,k:m)*v) * v';
    end
  end
end
