function P = interpola(m, d)
% Interpolação linear, de m para 2m+1 pontos por eixo, em dimensão d.
  k = 2*m+1; e = ones(k,1);
  B = spdiags([e/2 e e/2], [-2 -1 0], k, k); P1 = B(:,1:2:k-1); P = P1;
  for i = 2:d, P = kron(P, P1); end
end
