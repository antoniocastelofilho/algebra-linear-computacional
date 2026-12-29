function [B, d] = balanceia(A)
% B = inv(D)*A*D, D = diag(d), com potências de 2, para
% aproximar as normas da linha k e da coluna k.
  n = size(A,1);  d = ones(n,1);  mudou = true;
  while mudou
    mudou = false;
    for k = 1:n
      j = [1:k-1, k+1:n];
      c = norm(A(j,k));  r = norm(A(k,j));
      if c > 0 && r > 0
        f = 2^round(log2(r/c)/2);
        if (c*f)^2 + (r/f)^2 < 0.95*(c^2 + r^2)
          A(:,k) = A(:,k)*f;  A(k,:) = A(k,:)/f;
          d(k) = d(k)*f;  mudou = true;
        end
      end
    end
  end
  B = A;
end
