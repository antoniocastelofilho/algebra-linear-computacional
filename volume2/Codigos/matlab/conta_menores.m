function m = conta_menores(a, b, tau)
% Número de autovalores menores que tau da matriz
% simétrica tridiagonal (a,b), pelos sinais dos pivôs.
  m = 0;  d = 1;  b2 = [0; b(:).^2];
  minimo = realmin * max(1, max(b2));
  for i = 1:length(a)
    d = a(i) - tau - b2(i)/d;
    if abs(d) < minimo, d = -minimo; end
    if d < 0, m = m + 1; end
  end
end
