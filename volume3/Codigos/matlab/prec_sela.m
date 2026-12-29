function resolve = prec_sela(resolve_f, resolve_s, B)
% Precondicionador M = [F B'; 0 -S] do ponto de sela. Devolve r -> M\r.
  n = size(B,2);
  resolve = @(r) aplica(r, n, resolve_f, resolve_s, B);
end
function z = aplica(r, n, resolve_f, resolve_s, B)
  p = -resolve_s(r(n+1:end));
  z = [resolve_f(r(1:n) - B'*p); p];
end
