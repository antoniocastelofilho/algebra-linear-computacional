function y = prod_csr(p, c, v, x)
% y = A*x, com A no formato CSR.
  m = length(p) - 1;  y = zeros(m,1);
  for i = 1:m
    s = 0;
    for k = p(i):p(i+1)-1
      s = s + v(k) * x(c(k));
    end
    y(i) = s;
  end
end
