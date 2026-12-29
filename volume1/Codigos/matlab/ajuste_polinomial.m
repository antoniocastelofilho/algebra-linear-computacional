function c = ajuste_polinomial(t, y, grau)
% Coeficientes c do polinômio c(1) + c(2)*t + ... de grau
% 'grau' que melhor se ajusta aos pontos (t_i, y_i),
% por QR de Householder.
  t = t(:);  m = length(t);
  A = ones(m, grau+1);
  for j = 2:grau+1
    A(:,j) = A(:,j-1) .* t;          % matriz de Vandermonde
  end
  c = mq_householder(A, y(:));
end
