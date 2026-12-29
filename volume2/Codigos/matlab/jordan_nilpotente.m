function [J, S] = jordan_nilpotente(N)
% N com zeros na diagonal e abaixo dela. Devolve a
% matriz de Jordan J = inv(S)*N*S. Segue a
% demonstração e supõe aritmética exata.
  n = size(N,1);  J = N;  S = eye(n);
  for r = n-1:-1:1
    % J(r+1:n,r+1:n) tem a forma de Jordan; f e u:
    % primeira e última linha de cada bloco
    f = r+1;
    for i = r+2:n
      if J(i-1,i) == 0, f = [f i]; end
    end
    u = [f(2:end)-1, n];
    % passo 1: limpa a linha r
    for i = setdiff(r+1:n, u)
      [J, S] = sem_soma(J, S, -J(r,i+1), r, i);
    end
    q = find(J(r,f) ~= 0);
    if isempty(q), continue; end
    % passo 2: o maior bloco
    [m, t] = max(u(q) - f(q));  p = q(t);
    g = J(r,f(p));  J(r,:) = J(r,:)/g;
    J(:,r) = J(:,r)*g;  S(:,r) = S(:,r)*g;
    % passo 3: empurra as outras entradas para fora
    for b = setdiff(q, p)
      g = J(r,f(b));
      for s = 0:u(b)-f(b)
        [J, S] = sem_soma(J, S, g, f(p)+s, f(b)+s);
      end
    end
    % passo 4: reordena
    v = [1:r, f(p):u(p), setdiff(r+1:n, f(p):u(p))];
    J = J(v,v);  S = S(:,v);
  end
end
