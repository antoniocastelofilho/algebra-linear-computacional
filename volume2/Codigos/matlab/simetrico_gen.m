function [lam, X] = simetrico_gen(A, B)
% A*X = B*X*diag(lam) e X'*B*X = I, com A simétrica e B
% simétrica positivo-definida.
  G = cholesky_simples(B);              % B = G*G'
  C = G \ A;  C = (G \ C')';  C = (C + C')/2;
  [a, b, Q] = tridiag_hous(C);
  [lam, Q] = qr_tridiag(a, b, Q);
  [lam, i] = sort(lam);  X = G' \ Q(:,i);
end
