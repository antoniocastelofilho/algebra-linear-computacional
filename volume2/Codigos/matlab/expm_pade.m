function E = expm_pade(A)
% Exponencial de A: escala, aproximante de Padé, grau
% 6 e elevação repetida ao quadrado.
  n = size(A,1);  r = 6;
  s = max(0, ceil(log2(norm(A,1))) + 1);     % norma <= 1/2
  A = A / 2^s;
  c = 1;  X = eye(n);  N = X;  D = X;
  for j = 1:r
    c = c * (r-j+1) / (j*(2*r-j+1));
    X = A*X;
    N = N + c*X;  D = D + (-1)^j*c*X;
  end
  E = D \ N;                                 % E = inv(D)*N
  for k = 1:s, E = E*E; end
end
