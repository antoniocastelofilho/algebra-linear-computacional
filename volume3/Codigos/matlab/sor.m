function x = sor(A, b, x, omega)
% Uma varredura de SOR. Com omega = 1, Gauss-Seidel.
  for i = 1:length(b)
    x(i) = x(i) + omega * (b(i) - A(i,:)*x) / A(i,i);
  end
end
