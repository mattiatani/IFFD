function [U, Lambda] = setup_fd(knots, degree, drchlt_sides)
% SETUP_FD Setup of the exact d-dimensional Fast Diagonalization (FD) solver/preconditioner.
%
% Inputs:
%   knots        : 1 x d cell array of open knot vectors in each direction
%   degree       : 1 x d vector of spline degrees
%   drchlt_sides : vector of GeoPDEs boundary side indices with Dirichlet BCs
%
% Outputs:
%   U            : 1 x d cell array of M_k-orthonormal eigenvector matrices (n_k x n_k)
%   Lambda       : d-dimensional array (n_1 x ... x n_d) of Kronecker-sum eigenvalues
%                  (column vector of length n_1 if d == 1)

d = numel(knots);
assert(d >= 2, 'setup_fd requires dimension d >= 2.');

U         = cell(1, d);
Lambda_1d = cell(1, d);
n         = zeros(1, d);

for k = 1:d

    % Assemble 1D stiffness and mass matrices and apply Dirichlet BCs
    [Kk, Mk] = assemble_1d_matrices(knots{k}, degree(k));
    if ismember(2*k-1, drchlt_sides)
        Kk = Kk(2:end, 2:end);
        Mk = Mk(2:end, 2:end);
    end
    if ismember(2*k, drchlt_sides)
        Kk = Kk(1:end-1, 1:end-1);
        Mk = Mk(1:end-1, 1:end-1);
    end
    n(k) = size(Mk, 1);

    % Generalized eigenvalue problem Kk * u = lambda * Mk * u
    [Uk, Lambda_1d{k}] = eig(full(0.5*(Kk+Kk')), full(0.5*(Mk+Mk')), 'vector');

    % Explicit Mk-normalization so that Uk' * Mk * Uk = I
    norms = sqrt(diag(Uk' * Mk * Uk));
    U{k} = Uk ./ norms';
end

Lambda = zeros(n);
for k = 1:d
    shape = ones(1, d);
    shape(k) = n(k);
    Lambda = Lambda + reshape(Lambda_1d{k}, shape);
end

end

function [Stiff,Mass] = assemble_1d_matrices(knots,deg)
% This function assembles the 1D stiffness and mass matrix on [0 1].

[qn, qw] = msh_set_quad_nodes (knots, msh_gauss_nodes (deg+1));
space = sp_bspline_1d_param(knots, deg, qn);

msh.nqn = size(qn,1);
msh.nel = size(qn,2);
msh.jacdet = ones(msh.nqn,msh.nel);
msh.quad_weights = qw;
coeff = ones(msh.nqn,msh.nel);

Stiff = op_gradu_gradv (space, space, msh,coeff);
Mass = op_u_v(space, space, msh,coeff);

Stiff = (Stiff + Stiff')/2;
Mass = (Mass + Mass')/2;

end