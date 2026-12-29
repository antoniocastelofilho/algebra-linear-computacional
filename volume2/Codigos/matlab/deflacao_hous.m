function [B, w, v] = deflacao_hous(A, x)
% Com A*x = lambda*x, aplica H_v dos dois lados:
% H_v*A*H_v = [lambda w'; 0 B].
  v = x / norm(x);  s = sign(v(1));
  if s == 0, s = 1; end
  v(1) = v(1) + s;                       % H_v*x = -s*norm(x)*e1
  b = 2 / (v'*v);
  A = A - b * v * (v'*A);
  A = A - b * (A*v) * v';
  B = A(2:end,2:end);  w = A(1,2:end)';
end
