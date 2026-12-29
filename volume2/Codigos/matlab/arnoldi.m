function [Q, H] = arnoldi(f, b, k)
% Base ortonormal Q do espaço de Krylov K_k(A,b), com
% A*Q(:,1:k) = Q*H, H de ordem (k+1) x k. f(x) = A*x.
  n = length(b);  Q = zeros(n,k+1);  H = zeros(k+1,k);
  Q(:,1) = b / norm(b);
  for j = 1:k
    w = f(Q(:,j));  P = Q(:,1:j);
    for vez = 1:2                  % ortogonaliza duas vezes
      h = P'*w;  w = w - P*h;
      H(1:j,j) = H(1:j,j) + h;
    end
    H(j+1,j) = norm(w);
    if H(j+1,j) <= eps*norm(H(1:j,j))   % espaço invariante
      Q = P;  H = H(1:j,1:j);  return;
    end
    Q(:,j+1) = w / H(j+1,j);
  end
end
