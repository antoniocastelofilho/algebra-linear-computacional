function [lam, X, nprod] = lanczos_reinicio(f, b, p, m, tol)
% p autovalores de maior módulo de A simétrica, f(x)=A*x,
% com no máximo m+1 vetores guardados (m > p + 1).
  n = length(b);  Q = zeros(n,m+1);  T = zeros(m);
  Q(:,1) = b / norm(b);  j0 = 0;  nprod = 0;
  for ciclo = 1:1000
    for j = j0+1:m
      w = f(Q(:,j));  nprod = nprod + 1;  P = Q(:,1:j);
      h = P'*w;  w = w - P*h;
      g = P'*w;  w = w - P*g;
      T(1:j,j) = h + g;  beta = norm(w);
      if beta <= eps*norm(T(1:j,j))    % espaço invariante
        m = j;  beta = 0;  break;
      end
      Q(:,j+1) = w / beta;
      if j < m, T(j,j+1) = beta; end
    end
    T = triu(T(1:m,1:m));  T = T + triu(T,1)';
    [S, D] = eig(T);  t = diag(D);
    [~, i] = sort(abs(t), 'descend');  t = t(i);  S = S(:,i);
    if all(beta*abs(S(m,1:min(p,m))) <= tol*abs(t(1)))
      p = min(p,m);  lam = t(1:p);  X = Q(:,1:m)*S(:,1:p);  return;
    end
    l = p + floor((m - p)/2);          % vetores conservados
    Q(:,1:l) = Q(:,1:m)*S(:,1:l);
    Q(:,l+1) = Q(:,m+1);
    T = zeros(m);  T(1:l,1:l) = diag(t(1:l));  j0 = l;
  end
  error('sem convergência');
end
