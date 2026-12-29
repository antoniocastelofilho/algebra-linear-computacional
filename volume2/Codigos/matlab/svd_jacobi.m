function [U, s, V, varr] = svd_jacobi(A, tol)
% A = U*diag(s)*V' por rotações nas colunas de A
% (posto n): as colunas de A*V ficam ortogonais.
  n = size(A,2);  V = eye(n);
  for varr = 1:60
    girou = false;
    for p = 1:n-1
      for q = p+1:n
        i = [p q];  g = A(:,p)'*A(:,q);
        a = norm(A(:,p))^2;  b = norm(A(:,q))^2;
        if abs(g) > tol*sqrt(a*b)
          z = (b - a)/(2*g);
          t = 1/(abs(z) + sqrt(1 + z^2));
          if z >= 0, t = -t; end
          c = 1/sqrt(1 + t^2);  G = [c -c*t; c*t c];
          A(:,i) = A(:,i)*G;  V(:,i) = V(:,i)*G;
          girou = true;
        end
      end
    end
    if ~girou, break; end
  end
  s = sqrt(sum(A.^2, 1))';
  [s, j] = sort(s, 'descend');
  U = A(:,j) ./ s';  V = V(:,j);
end
