function [H, tau] = qr_translacao(H, tipo)
% Um passo do algoritmo QR em H Hessenberg superior.
% tipo: 0 = sem translação, 1 = Rayleigh, 2 = Wilkinson.
  n = size(H,1);  tau = 0;
  if tipo == 1, tau = H(n,n); end
  if tipo == 2
    e = eig(H(n-1:n,n-1:n));
    [~, j] = min(abs(e - H(n,n)));  tau = e(j);
  end
  H = H - tau*eye(n);  C = zeros(1,n-1);  S = C;
  for k = 1:n-1                        % H = Q*R
    r = norm(H(k:k+1,k));
    if r == 0, C(k) = 1; else
      C(k) = H(k,k)/r;  S(k) = H(k+1,k)/r; end
    G = [C(k)' S(k)'; -S(k) C(k)];
    H(k:k+1,k:n) = G * H(k:k+1,k:n);
  end
  for k = 1:n-1                        % R*Q
    G = [C(k)' S(k)'; -S(k) C(k)];
    H(1:k+1,k:k+1) = H(1:k+1,k:k+1) * G';
  end
  H = H + tau*eye(n);
end
