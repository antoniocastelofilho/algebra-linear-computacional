function [d, Q, varr] = jacobi_sim(A, tol)
% Autovalores e autovetores de A simétrica pelo método
% cíclico de Jacobi: Q'*A*Q = diag(d).
  n = size(A,1);  Q = eye(n);
  for varr = 1:50
    girou = false;
    for p = 1:n-1
      for q = p+1:n
        if abs(A(p,q)) > tol*sqrt(abs(A(p,p)*A(q,q)))
          z = (A(q,q) - A(p,p)) / (2*A(p,q));
          t = 1 / (abs(z) + sqrt(1 + z^2));
          if z >= 0, t = -t; end
          c = 1/sqrt(1 + t^2);  s = c*t;
          G = [c s; -s c];  i = [p q];
          A(i,:) = G*A(i,:);  A(:,i) = A(:,i)*G';
          A(p,q) = 0;  A(q,p) = 0;
          Q(:,i) = Q(:,i)*G';  girou = true;
        end
      end
    end
    if ~girou, break; end
  end
  d = diag(A);
end
