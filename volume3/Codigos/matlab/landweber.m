function x = landweber(prod, prodt, b, omega, kmax)
% Iteração x <- x + omega*A'*(b - A*x), a partir de x = 0.
  x = 0*prodt(b);
  for k = 1:kmax
    x = x + omega*prodt(b - prod(x));
  end
end
