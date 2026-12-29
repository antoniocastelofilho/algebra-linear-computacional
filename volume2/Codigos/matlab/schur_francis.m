function [T, Q, passos] = schur_francis(A)
% Forma de Schur real: T = Q'*A*Q, pelo algoritmo de
% Francis com deflação.
  [T, Q] = hess_hous(A);  q = size(A,1);
  passos = 0;  it = 0;
  while q > 1
    p = q;                       % procura uma subdiagonal nula
    while p > 1
      g = abs(T(p-1,p-1)) + abs(T(p,p));
      if g == 0, g = norm(T,1); end
      if abs(T(p,p-1)) <= eps*g, T(p,p-1) = 0; break; end
      p = p - 1;
    end
    if p == q                    % autovalor isolado
      q = q - 1;  it = 0;
    elseif p == q-1              % bloco 2x2 isolado
      [T, Q] = separa_bloco2(T, Q, p);
      q = q - 2;  it = 0;
    else
      it = it + 1;  passos = passos + 1;
      if it > 60, error('sem convergência'); end
      if mod(it,10) == 0         % translação excepcional
        w = abs(T(q,q-1)) + abs(T(q-1,q-2));
        s = 1.5*w;  t = w^2;
      else
        s = T(q-1,q-1) + T(q,q);
        t = T(q-1,q-1)*T(q,q) - T(q-1,q)*T(q,q-1);
      end
      [T, Q] = passo_francis(T, Q, p, q, s, t);
    end
  end
end
