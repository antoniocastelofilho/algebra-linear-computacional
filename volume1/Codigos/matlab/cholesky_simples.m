function G = cholesky_simples(A)
  n = size(A,1);  G = zeros(n);
  for k = 1:n
    s = A(k,k) - G(k,1:k-1) * G(k,1:k-1)';
    if s <= 0, error('A não é positivo-definida'); end
    G(k,k) = sqrt(s);
    G(k+1:n,k) = (A(k+1:n,k) ...
                  - G(k+1:n,1:k-1) * G(k,1:k-1)') / G(k,k);
  end
end
