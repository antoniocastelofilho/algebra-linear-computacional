function G = cholinc(A)
% Cholesky incompleta, com zeros onde A tem zeros.
  G = tril(full(A)); S = G ~= 0; n = size(A,1);
  for k = 1:n
    G(k,k) = sqrt(G(k,k)); G(k+1:n,k) = G(k+1:n,k)/G(k,k);
    for j = k + find(S(k+1:n,k))'
      G(j:n,j) = G(j:n,j) - G(j:n,k)*G(j,k).*S(j:n,j);
    end
  end
end
