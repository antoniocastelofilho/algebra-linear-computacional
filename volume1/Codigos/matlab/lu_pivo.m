function [L, U, p] = lu_pivo(A)
% A(p,:) = L*U, com p vetor de permutação.
  n = size(A,1);  p = 1:n;
  for k = 1:n-1
    [~, r] = max(abs(A(k:n,k)));  r = r + k - 1;
    A([k r],:) = A([r k],:);  p([k r]) = p([r k]);  % T_{k,r}
    if A(k,k) ~= 0
      A(k+1:n,k) = A(k+1:n,k) / A(k,k);
      A(k+1:n,k+1:n) = A(k+1:n,k+1:n) ...
                       - A(k+1:n,k) * A(k,k+1:n);
    end
  end
  L = tril(A,-1) + eye(n);  U = triu(A);
end
