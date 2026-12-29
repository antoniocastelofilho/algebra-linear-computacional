function [Q, R] = gram_schmidt(A, modificado)
% Gram-Schmidt clássico (modificado = false)
% ou modificado (modificado = true).
  [m, n] = size(A);  Q = zeros(m,n);  R = zeros(n);
  for k = 1:n
    v = A(:,k);
    for j = 1:k-1
      if modificado
        R(j,k) = Q(:,j)' * v;        % projeta o vetor já atualizado
      else
        R(j,k) = Q(:,j)' * A(:,k);   % projeta a coluna original
      end
      v = v - R(j,k) * Q(:,j);
    end
    R(k,k) = norm(v);  Q(:,k) = v / R(k,k);
  end
end
