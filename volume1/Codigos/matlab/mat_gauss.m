function L = mat_gauss(A, k)
% Retorna L_k = I - l_k e_k^T tal que L_k*A tem zeros
% na coluna k abaixo da diagonal. Supõe A(k,k) ~= 0.
  n = size(A,1);
  l = zeros(n,1);
  l(k+1:n) = A(k+1:n,k) / A(k,k);
  ek = zeros(n,1);  ek(k) = 1;
  L = eye(n) - l*ek';
end
