function G = rot_c(x, y)
% Matriz unitária 2x2, com G*[x; y] = [r; 0], r >= 0.
  r = hypot(abs(x), abs(y));
  if r == 0, G = eye(2);
  else, G = [x' y'; -y x] / r; end
end
