function x = mq_restricoes(A, b, C, d)
% Resolve min ||A*x - b||_2 sujeito a C*x = d, com C p x n
% de posto p < n e Nuc(A) e Nuc(C) com interseção nula.
  [p, n] = size(C);
  [Q, R] = qr_householder(C');               % C' = Q*[R1; 0]
  y = subst_progressiva(R(1:p,1:p)', d);     % R1'*y = d
  B = A * Q;                                 % reflexões nas colunas
  z = mq_householder(B(:,p+1:n), b - B(:,1:p) * y);
  x = Q * [y; z];
end
