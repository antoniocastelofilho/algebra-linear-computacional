function X = sylvester_tri(A, B, C)
% Resolve A*X - X*B = C, com A e B triangulares superiores
% sem autovalores em comum.
  [m, n] = size(C);  X = zeros(m,n);
  for j = 1:n
    f = C(:,j) + X(:,1:j-1) * B(1:j-1,j);
    for i = m:-1:1
      g = f(i) - A(i,i+1:m) * X(i+1:m,j);
      X(i,j) = g / (A(i,i) - B(j,j));
    end
  end
end
