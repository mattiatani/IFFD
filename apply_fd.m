function z = apply_fd(r, U, Lambda)
% APPLY_FD Apply the exact d-dimensional Fast Diagonalization operator z = A^{-1} r.
%
% Inputs:
%   r      : right-hand side / residual vector of length prod(n)
%            (or d-dimensional array of size n)
%   U      : 1 x d cell array of M_k-orthonormal eigenvector matrices from setup_fd
%   Lambda : d-dimensional array of Kronecker-sum eigenvalues from setup_fd
%
% Output:
%   z      : result vector/array with the same shape as r

d = numel(U);
assert(d >= 2, 'apply_fd requires dimension d >= 2.');

n   = cellfun(@(Uk) size(Uk, 1), U);
X   = reshape(r, n);
rot = [2:d, 1];
sz  = n;

% 1. Analysis step: apply U_k' along each mode k = 1, ..., d
for k = 1:d
    X_mat = U{k}' * reshape(X, sz(1), []);
    X     = permute(reshape(X_mat, sz), rot);
    sz    = sz(rot);
end

% 2. Diagonal inversion in modal space
X = X ./ Lambda;

% 3. Synthesis step: apply U_k along each mode k = 1, ..., d
for k = 1:d
    X_mat = U{k} * reshape(X, sz(1), []);
    X     = permute(reshape(X_mat, sz), rot);
    sz    = sz(rot);
end

z = reshape(X, size(r));

end