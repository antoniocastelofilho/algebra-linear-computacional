function [B, S] = separa_triangular(T)
% T e B = inv(S)*T*S triangulares superiores, com a
% mesma diagonal, e B(i,k) = 0 sempre que
% T(i,i) ~= T(k,k).
  n = size(T,1);  B = T;  S = eye(n);
  for k = 2:n
    for i = k-1:-1:1
      if B(i,i) ~= B(k,k)
        beta = B(i,k) / (B(i,i) - B(k,k));
        [B, S] = sem_soma(B, S, beta, i, k);
        B(i,k) = 0;
      end
    end
  end
end
