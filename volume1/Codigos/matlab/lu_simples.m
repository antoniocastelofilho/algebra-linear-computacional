function A = lu_simples(A)
% Ao final, tril(A,-1)+eye(n) = L e triu(A) = U.
  n = size(A,1);
  for k = 1:n-1
    A(k+1:n,k) = A(k+1:n,k) / A(k,k);              % l_k
    A(k+1:n,k+1:n) = A(k+1:n,k+1:n) ...
                     - A(k+1:n,k) * A(k,k+1:n);    % L_k * A
  end
end
