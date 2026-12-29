function x = resolve_circulante(c, b)
% Resolve A*x = b, A circulante com primeira coluna c.
  x = ifft(fft(b) ./ fft(c));
  if isreal(c) && isreal(b), x = real(x); end
end
