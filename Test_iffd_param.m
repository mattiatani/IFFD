% TEST_IFFD_PARAM
% Benchmarks h- and p-robustness of the IFFD preconditioner on the
% d-dimensional parametric domain [0 1]^d

clear;

% Benchmark parameters
d = 3;                       % Dimension of the problem
drchlt_sides = [1 2 3 4];    % Full homogeneous Dirichlet BCs
lmin = 3;   lmax = 4;        % Refinement levels
degmin = 2; degmax = 3;      % Spline degrees
tol   = 1e-8;                % Relative residual tolerance for PCG
maxit = 500;                 % Maximum PCG iterations

fprintf('\n CG Tol = %.2e \n',tol);
fprintf('\n     CG+IFFD Its \n');
fprintf('l/p');
for deg=degmin:degmax
    fprintf('    %d',deg);
end
fprintf('\n-----------------------------------\n');

for l = lmin:lmax
    fprintf(' %d   ',l);
    for deg = degmin:degmax
        degree = deg*ones(1,d);
        knots = kntrefine([0 0 1 1], 2^l - 1, deg, deg - 1);
        knots = repmat({knots}, 1, d);

        % Assemble univariate stiffness and mass matrices restricted to active DOFs
        K = cell(1, d); 
        M = cell(1, d);
        for k = 1:d
            [Kk,Mk] = assemble_1d_matrices(knots{k},degree(k));
            if ismember(2*k-1,drchlt_sides)
                Kk = Kk(2:end,2:end); 
                Mk = Mk(2:end,2:end);
            end
            if ismember(2*k,drchlt_sides)
                Kk = Kk(1:end-1,1:end-1); 
                Mk = Mk(1:end-1,1:end-1);
            end
            M{k} = Mk; K{k} = Kk;
        end
        rhs = randn(prod(cellfun(@(A) size(A, 1), M)),1);

        % Setup and solve matrix-free parametric system with IFFD
        prec = setup_iffd(knots, degree, drchlt_sides);
        [sol,flag,relres,Its] = pcg(@(x)apply_stiffness_param(x,K,M), rhs, tol, maxit, @(x)apply_iffd(x,prec,degree));
        fprintf('  %d  ',Its);
    end
    fprintf('\n');
end

function y = apply_stiffness_param(x, K, M)
% APPLY_STIFFNESS_PARAM Matrix-vector product y = A * x for the d-dimensional
% stiffness matrix on the parametric domain:
%   A = sum_{k=1}^d (M_d kron ... kron M_{k+1} kron K_k kron M_{k-1} kron ... kron M_1)
%
% Inputs:
%   x : vector of length prod(n) (or d-dimensional array of size n)
%   K : 1 x d cell array of univariate stiffness matrices (n_j x n_j)
%   M : 1 x d cell array of univariate mass matrices (n_j x n_j)
%
% Output:
%   y : result vector/array with the same shape as x

d = numel(K);
n = cellfun(@(A) size(A, 1), M);
X = reshape(x, n);
Y = zeros(n);
rot = [2:d, 1];

for k = 1:d
    T = X;
    sz = n;
    for j = 1:d
        T_mat = reshape(T, sz(1), []);
        if j == k
            T_mat = K{j} * T_mat;
        else
            T_mat = M{j} * T_mat;
        end
        T = permute(reshape(T_mat, sz), rot);
        sz = sz(rot);
    end
    Y = Y + T;
end
y = reshape(Y, size(x));
end