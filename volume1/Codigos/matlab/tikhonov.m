function x = tikhonov(A, b, mu)
% Resolve min ||A*x - b||_2^2 + mu^2 * ||x||_2^2, mu > 0,
% por Householder na matriz aumentada [A; mu*I].
  n = size(A,2);
  x = mq_householder([A; mu * eye(n)], [b; zeros(n,1)]);
end
