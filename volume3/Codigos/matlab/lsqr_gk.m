function [x, normas] = lsqr_gk(prod, prodt, b, tol, kmax)
% LSQR a partir de x = 0 (o nome lsqr já existe no MATLAB).
  fi = norm(b); normas = fi; v = prodt(b);
  if ~any(v), x = v; return, end      % b = 0 ou A'*b = 0
  u = b/fi; alfa = norm(v)/fi; v = v/fi/alfa;
  x = 0*v; d = v; rho = alfa; alvo = tol*alfa*fi;
  for k = 1:kmax
    u = prod(v) - alfa*u; beta = norm(u);
    if beta > 0, u = u/beta; end
    z = prodt(u) - beta*v; alfa = norm(z);
    t = hypot(rho, beta); c = rho/t; s = beta/t;
    x = x + c*fi/t*d; fi = s*fi; normas(end+1) = fi;
    if fi*alfa*abs(c) <= alvo, break, end
    v = z/alfa; d = v - s*alfa/t*d; rho = -c*alfa;
  end
end
