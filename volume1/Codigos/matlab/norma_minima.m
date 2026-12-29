function x = norma_minima(A, b)
% Solução de menor norma de A*x = b, com A m x n de
% posto m <= n, por QR de Householder de A'.
  [m, n] = size(A);
  [Q, R] = qr_householder(A');               % A' = Q*[R1; 0]
  y = subst_progressiva(R(1:m,1:m)', b);     % R1'*y = b
  x = Q(:,1:m) * y;
end
