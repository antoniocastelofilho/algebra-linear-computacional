function [lam, V] = posto1_diag(d, z, rho)
% Autovalores e autovetores de diag(d) + rho*z*z'.
  if rho < 0
    [lam, V] = posto1_diag(-d, z, -rho);  lam = -lam;
    return;
  end
  n = length(d);  [d, i] = sort(d(:));  z = z(i);  z = z(:);
  P = eye(n);  V = P(:,i);
  tol = 8*eps*max(max(abs(d)), rho*(z'*z));  u = 0;
  for k = 1:n                              % deflação
    if rho*abs(z(k))*norm(z) <= tol, z(k) = 0; continue; end
    if u > 0 && d(k) - d(u) <= tol
      [c, s] = rot_givens(z(k), z(u));     % anula z(u)
      z(k) = c*z(k) + s*z(u);  z(u) = 0;
      V(:,[k u]) = V(:,[k u]) * [c -s; s c];
    end
    u = k;
  end
  a = find(z);  m = length(a);  lam = d;
  if m == 0, return; end
  D = d(a);  z2 = z(a).^2;  Dif = zeros(m);
  f = [D(2:m); D(m) + rho*sum(z2)];        % extremos da direita
  for j = 1:m                              % equação secular
    h = (f(j) - D(j))/2;  o = D(j);
    if j < m && 1 + rho*sum(z2./(D - o - h)) < 0
      o = f(j);  e1 = -h;  e2 = 0;
    else
      e1 = 0;  e2 = f(j) - o;
      if j < m, e2 = h; end
    end
    while true
      x = (e1 + e2)/2;
      if x <= e1 || x >= e2, break; end
      if 1 + rho*sum(z2./(D - o - x)) < 0, e1 = x;
      else, e2 = x; end
    end
    if e1 ~= 0, x = e1; else, x = e2; end
    Dif(:,j) = (D - o) - x;  lam(a(j)) = o + x;
  end
  W = zeros(m);                       % autovetores
  for i = 1:m
    k = [1:i-1, i+1:m];
    q = prod(Dif(i,k)' ./ (D(i) - D(k)));
    W(i,:) = sign(z(a(i)))*sqrt(-Dif(i,i)*q/rho);
  end
  W = W ./ Dif;
  for j = 1:m, W(:,j) = W(:,j)/norm(W(:,j)); end
  V(:,a) = V(:,a) * W;
end
