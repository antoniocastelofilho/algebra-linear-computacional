function X = restaura_imagem(B, c, mu)
% Restaura a imagem B = A*X*A' + ruído, A circulante com
% primeira coluna c, por Tikhonov com parâmetro mu >= 0.
  lam = fft(c(:)) * fft(c(:)).';       % autovalores do borramento
  Y = conj(lam) .* fft2(B) ./ (abs(lam).^2 + mu^2);
  X = real(ifft2(Y));
end
