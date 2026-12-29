function y = fft_recursiva(x)
% Transformada discreta de Fourier de x, n potência de 2.
  n = length(x);  y = x(:);
  if n > 1
    p = fft_recursiva(x(1:2:n));       % posições ímpares
    q = fft_recursiva(x(2:2:n));       % posições pares
    d = exp(-2i*pi * (0:n/2-1)' / n);
    y = [p + d .* q; p - d .* q];
  end
end
