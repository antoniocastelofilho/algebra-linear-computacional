function tipo = grossos(S)
% Pontos grossos (1) e finos (0). Procura simples do maior peso.
  n = size(S,1); peso = full(sum(S,1))'; tipo = -ones(n,1); St = S';
  while any(tipo < 0)
    p = peso; p(tipo >= 0) = -1; [m,i] = max(p); tipo(i) = 1;
    for j = find(S(:,i))'
      if tipo(j) < 0
        tipo(j) = 0; k = find(St(:,j)); k = k(tipo(k) < 0);
        peso(k) = peso(k) + 1;
      end
    end
  end
end
