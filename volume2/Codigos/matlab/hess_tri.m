function [A, B, Q, Z] = hess_tri(A, B)
% Q'*A*Z Hessenberg superior e Q'*B*Z triangular superior.
  n = size(A,1);  Z = eye(n);
  [Q, B] = qr(B);  A = Q'*A;
  for j = 1:n-2
    for i = n:-1:j+2
      l = [i-1 i];
      G = rot_c(A(i-1,j), A(i,j));      % anula A(i,j)
      A(l,:) = G*A(l,:);  B(l,:) = G*B(l,:);
      Q(:,l) = Q(:,l)*G';  A(i,j) = 0;
      H = rot_c(B(i,i), -B(i,i-1))';    % anula B(i,i-1)
      A(:,l) = A(:,l)*H;  B(:,l) = B(:,l)*H;
      Z(:,l) = Z(:,l)*H;  B(i,i-1) = 0;
    end
  end
end
