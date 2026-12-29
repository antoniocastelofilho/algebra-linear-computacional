function Y = transf_senos(X)
% Y = S_n*X, S_n a matriz da transformada de senos, por uma
% FFT de comprimento 2(n+1) aplicada a cada coluna.
  [n, q] = size(X);  z = zeros(1,q);
  W = fft([z; X; z; -X(n:-1:1,:)]);          % extensão ímpar
  Y = -imag(W(2:n+1,:)) / sqrt(2*(n+1));
end
