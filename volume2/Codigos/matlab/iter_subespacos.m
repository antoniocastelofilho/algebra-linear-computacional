function [Q, T] = iter_subespacos(A, Q, kmax)
% Iteração de subespaços; Q tem colunas ortonormais.
% Devolve T = Q'*A*Q.
  for k = 1:kmax
    [Q, R] = qr(A*Q, 0);
  end
  T = Q'*A*Q;
end
