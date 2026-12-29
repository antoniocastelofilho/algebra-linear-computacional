function x = mq_householder(A, b)
% Resolve min ||A*x - b||_2, A m x n de posto n.
% As reflexões H_{v_k} são aplicadas a A e a b,
% sem formar Q.
  [m, n] = size(A);
  for k = 1:n
    v = A(k:m,k);
    s = -sign(v(1));  if s == 0, s = -1; end
    alfa = s * norm(v);  v(1) = v(1) - alfa;
    if v' * v > 0                    % v = 0: coluna já nula
      beta = 2 / (v' * v);
      A(k:m,k:n) = A(k:m,k:n) - beta * v * (v' * A(k:m,k:n));
      b(k:m) = b(k:m) - beta * v * (v' * b(k:m));
    end
  end
  R = triu(A(1:n,1:n));  d = abs(diag(R));
  if min(d) <= n * eps * max(d)
    warning('A tem posto numericamente incompleto');
  end
  x = subst_regressiva(R, b(1:n));
end
