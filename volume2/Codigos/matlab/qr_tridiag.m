function [a, Q, passos] = qr_tridiag(a, b, Q)
% Autovalores da matriz tridiagonal (a,b) pelo algoritmo
% QR implícito com translação de Wilkinson. Se T = Q'*A*Q
% na entrada, as colunas de Q são autovetores na saída.
  q = length(a);  passos = 0;
  while q > 1
    p = q;
    while p > 1
      if abs(b(p-1)) <= eps*(abs(a(p-1)) + abs(a(p)))
        b(p-1) = 0;  break;
      end
      p = p - 1;
    end
    if p == q, q = q - 1;  continue; end
    passos = passos + 1;
    d = (a(q-1) - a(q))/2;  sg = 1;  if d < 0, sg = -1; end
    tau = a(q) - b(q-1)^2 / (d + sg*hypot(d, b(q-1)));
    x = a(p) - tau;  y = b(p);
    for k = p:q-1
      [c, s] = rot_givens(x, y);
      if k > p, b(k-1) = c*x + s*y; end
      w = c*a(k) + s*b(k);  z = c*b(k) + s*a(k+1);
      u = -s*a(k) + c*b(k);  t = -s*b(k) + c*a(k+1);
      a(k) = c*w + s*z;  b(k) = -s*w + c*z;
      a(k+1) = -s*u + c*t;
      if k < q-1                     % a saliência
        x = b(k);  y = s*b(k+1);  b(k+1) = c*b(k+1);
      end
      Q(:,[k k+1]) = Q(:,[k k+1]) * [c -s; s c];
    end
  end
end
