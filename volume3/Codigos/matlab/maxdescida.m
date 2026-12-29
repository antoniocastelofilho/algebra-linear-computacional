function [x, k] = maxdescida(prod, b, x, tol, kmax)
% Máxima descida, A positivo-definida, prod(r) = A*r.
  r = b - prod(x);
  for k = 0:kmax-1
    if norm(r) <= tol*norm(b), return, end
    q = prod(r); alfa = (r'*r) / (r'*q);
    x = x + alfa*r; r = r - alfa*q;
  end
  k = kmax;
end
