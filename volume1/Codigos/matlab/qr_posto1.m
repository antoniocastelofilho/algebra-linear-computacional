function [Q, R] = qr_posto1(Q, R, u, v)
% Dados A = Q*R (Q m x m) e u, v, atualiza Q e R para que
% A + u*v' = Q*R, com duas varreduras de rotações de Givens.
  [m, n] = size(R);  w = Q' * u;
  for k = m-1:-1:1                   % w -> r*e_1, R -> Hessenberg
    [c, s] = rot_givens(w(k), w(k+1));  G = [c s; -s c];
    w([k k+1]) = G * w([k k+1]);
    R([k k+1],k:n) = G * R([k k+1],k:n);
    Q(:,[k k+1]) = Q(:,[k k+1]) * G';
  end
  R(1,:) = R(1,:) + w(1) * v';
  for k = 1:min(n, m-1)              % Hessenberg -> triangular
    [c, s] = rot_givens(R(k,k), R(k+1,k));  G = [c s; -s c];
    R([k k+1],k:n) = G * R([k k+1],k:n);  R(k+1,k) = 0;
    Q(:,[k k+1]) = Q(:,[k k+1]) * G';
  end
end
