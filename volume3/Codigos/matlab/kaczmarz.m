function x = kaczmarz(A, b, x, ordem, omega)
% Projeta x sobre o hiperplano de cada equação, na ordem dada.
% omega, opcional, multiplica cada correção.
  if nargin < 5, omega = 1; end
  for i = ordem
    a = A(i,:)';
    x = x + omega*(b(i) - a'*x) / (a'*a) * a;
  end
end
