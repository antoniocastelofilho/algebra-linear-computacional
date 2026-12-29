function [T, Q] = separa_bloco2(T, Q, k)
% Se o bloco 2x2 em k:k+1 tem autovalores reais, uma
% rotação o torna triangular superior.
  a = T(k,k); b = T(k,k+1); c = T(k+1,k); d = T(k+1,k+1);
  h = (a - d)/2;  delta = h^2 + b*c;
  if delta >= 0
    if h >= 0, r = h + sqrt(delta);     % autovalor: d + r
    else,      r = h - sqrt(delta); end
    [co, si] = rot_givens(r, c);        % autovetor (r, c)
    G = [co si; -si co];  i = [k k+1];
    T(i,k:end) = G * T(i,k:end);
    T(1:k+1,i) = T(1:k+1,i) * G';
    Q(:,i) = Q(:,i) * G';  T(k+1,k) = 0;
  end
end
