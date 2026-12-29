function [Q, R] = qr_givens(A)
% Decomposição A = Q*R por rotações de Givens: a entrada
% (i,k) é zerada por G_{k,i}, que mistura as linhas k e i.
  [m, n] = size(A);  Q = eye(m);  R = A;
  for k = 1:min(n, m-1)
    for i = k+1:m
      if R(i,k) ~= 0
        [c, s] = rot_givens(R(k,k), R(i,k));
        G = [c s; -s c];
        R([k i],:) = G * R([k i],:);
        R(i,k) = 0;                     % zero exato
        Q(:,[k i]) = Q(:,[k i]) * G';   % Q = G_1'*G_2'*...
      end
    end
  end
end
