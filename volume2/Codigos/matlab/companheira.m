function C = companheira(c)
% Matriz companheira de
% p(t) = t^n + c(n) t^(n-1) + ... + c(2) t + c(1).
  n = length(c);
  C = [zeros(1,n-1); eye(n-1)];
  C = [C, -c(:)];
end
