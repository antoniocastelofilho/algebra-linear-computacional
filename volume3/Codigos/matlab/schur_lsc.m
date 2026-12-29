function resolve = schur_lsc(F, B, d)
% Aproximação de S^{-1}, com S = B F^{-1} B', pelo comutador; d é a
% diagonal da matriz de massa da velocidade.
  T = spdiags(1./d, 0, length(d), length(d));
  W = B*T*F*T*B'; L = B*T*B';
  resolve = @(r) L\(W*(L\r));
end
