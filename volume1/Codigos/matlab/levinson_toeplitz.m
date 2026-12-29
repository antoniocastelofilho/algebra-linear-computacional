function [x, beta] = levinson_toeplitz(t, b)
% Resolve T*x = b, T simétrica positivo-definida de Toeplitz
% com primeira coluna t. beta contém os pivôs de T = L*D*L'.
  n = length(b);  x = b(1) / t(1);  y = zeros(0,1);
  beta = zeros(n,1);  beta(1) = t(1);
  for k = 1:n-1
    r = t(k:-1:2);                       % J*r_{k-1}
    a = -(t(k+1) + r' * y) / beta(k);
    y = [y + a * y(end:-1:1); a];        % T_k*y = -r_k
    beta(k+1) = (1 - a^2) * beta(k);
    m = (b(k+1) - t(k+1:-1:2)' * x) / beta(k+1);
    x = [x + m * y(end:-1:1); m];        % T_{k+1}*x = b(1:k+1)
  end
end
