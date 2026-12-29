function [lam, Q] = dividir_conquistar(a, b)
% Autovalores e autovetores da matriz tridiagonal (a,b).
  n = length(a);
  if n == 1, lam = a;  Q = 1;  return; end
  m = floor(n/2);  rho = b(m);
  a(m) = a(m) - rho;  a(m+1) = a(m+1) - rho;
  [d1, Q1] = dividir_conquistar(a(1:m), b(1:m-1));
  [d2, Q2] = dividir_conquistar(a(m+1:n), b(m+1:n-1));
  z = [Q1(m,:)'; Q2(1,:)'];
  [lam, V] = posto1_diag([d1; d2], z, rho);
  Q = [Q1*V(1:m,:); Q2*V(m+1:n,:)];
end
