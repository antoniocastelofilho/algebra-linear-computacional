% The same problems of chap3_4_examples.py, parts 4c and 4d.
A = randn(4000); b = A(:,1); S = A(1:1500,1:1500); S = S + S'; C = A(1:1000,1:1000);
y = A\b; tic; y = A\b; t1 = toc; tic; [V,D] = eig(S); t2 = toc; tic; [U,E,V] = svd(C); t3 = toc; tic; B = A*A; t4 = toc;
printf('solve4000 %.3f eigh1500 %.3f svd1000 %.3f AB %.3f\n', t1, t2, t3, t4);
n = 500; U = triu(randn(n)) + 60*eye(n); b = randn(n,1); x = b; tic;
for i = n:-1:1
  for j = i+1:n, x(i) = x(i) - U(i,j)*x(j); end
  x(i) = x(i)/U(i,i);
end
t1 = toc; tic; y = U\b; t2 = toc;
printf('loops n=500 %.2e backslash %.2e\n', t1, t2);
