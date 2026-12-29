function [H, Q] = passo_francis(H, Q, p, q, s, t)
% Passo duplo implícito no bloco ativo p:q (q >= p+2).
% s e t: soma e produto das duas translações.
  x = [H(p,p)*(H(p,p) - s) + t + H(p,p+1)*H(p+1,p)
       H(p+1,p) * (H(p,p) + H(p+1,p+1) - s)
       H(p+1,p) * H(p+2,p+1)];
  for k = p:q-1
    i = k:min(k+2,q);
    v = householder(x);
    [H, Q] = semel_hous(H, Q, v, i, max(k-1,1), min(k+3,q));
    if k > p, H(i(2:end),k-1) = 0; end
    x = H(k+1:min(k+3,q),k);         % a saliência seguinte
  end
end
