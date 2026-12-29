function U = poisson_rapida(f, n)
% Resolve o mesmo sistema de poisson2d com a transformada de
% senos, em O(n^2 log n) flops.
  h = 1/(n+1);  t = (1:n)' * h;
  [X, Y] = ndgrid(t, t);
  lam = 4 * sin(pi*t/2).^2;                  % autovalores de T
  B = transf_senos(transf_senos(h^2 * f(X, Y))')';
  U = transf_senos(transf_senos(B ./ (lam + lam'))')';
end
