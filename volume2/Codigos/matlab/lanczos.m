function [a, b, Q] = lanczos(f, q, k, reort)
% k passos de Lanczos para A simétrica, f(x) = A*x:
% Q'*A*Q tridiagonal, com diagonal a e subdiagonal b.
% b(k): fator do resíduo. reort: reortogonaliza.
  n = length(q);  Q = zeros(n,k+1);
  a = zeros(k,1);  b = zeros(k,1);
  Q(:,1) = q / norm(q);  ant = zeros(n,1);  beta = 0;
  for j = 1:k
    w = f(Q(:,j)) - beta*ant;
    a(j) = Q(:,j)'*w;
    w = w - a(j)*Q(:,j);
    if reort
      for vez = 1:2, w = w - Q(:,1:j)*(Q(:,1:j)'*w); end
    end
    beta = norm(w);  b(j) = beta;  ant = Q(:,j);
    if beta == 0, break; end
    Q(:,j+1) = w / beta;
  end
end
