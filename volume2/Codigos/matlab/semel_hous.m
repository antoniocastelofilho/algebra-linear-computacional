function [A, Q] = semel_hous(A, Q, v, i, c, l)
% Semelhança H_v*A*H_v, com H_v atuando nos índices i.
% Altera as linhas i, colunas c:n, e as colunas i,
% linhas 1:l. Acumula Q = Q*H_v.
  if any(v)
    b = 2 / (v'*v);
    A(i,c:end) = A(i,c:end) - b * v * (v'*A(i,c:end));
    A(1:l,i) = A(1:l,i) - b * (A(1:l,i)*v) * v';
    Q(:,i) = Q(:,i) - b * (Q(:,i)*v) * v';
  end
end
