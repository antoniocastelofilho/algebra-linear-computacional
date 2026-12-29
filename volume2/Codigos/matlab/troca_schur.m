function [T, Q] = troca_schur(T, Q, k)
% Troca os elementos diagonais k e k+1 de T triangular
% superior por uma semelhança de Givens.
  a = T(k,k);  b = T(k+1,k+1);
  if a ~= b
    [c, s] = rot_givens(T(k,k+1), b - a);
    G = [c s; -s c];  i = [k k+1];
    T(i,k:end) = G * T(i,k:end);
    T(1:k+1,i) = T(1:k+1,i) * G';
    Q(:,i) = Q(:,i) * G';  T(k+1,k) = 0;
  end
end
