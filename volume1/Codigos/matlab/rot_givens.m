function [c, s] = rot_givens(xi, xj)
  if xj == 0
    c = 1;  s = 0;
    if xi < 0, c = -1; end   % garante r = |xi| >= 0
  else
    r = hypot(xi, xj);     % evita overflow em sqrt(xi^2+xj^2)
    c = xi / r;  s = xj / r;
  end
end
