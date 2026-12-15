% TEST_IFFD_THICK_RING
% Compares FD vs. IFFD preconditioned CG iterations on the 3D thick ring,
% for different spline degrees and dyadic refinement levels

clear;

% Benchmark parameters
lmin = 3;   lmax = 4;                % Refinement levels (aligned with Data_thick_ring.m)
degmin = 2; degmax = 3;              % Spline degrees
tol   = 1e-8;                        % Relative residual tolerance for PCG
maxit = 500;                         % Maximum PCG iterations

fprintf('\n     CG + FD / IFFD Its (tol = %.0e)\n',tol);
fprintf('l/p');
for deg=degmin:degmax
    fprintf('      %d',deg);
end
fprintf('\n--------------------------------------\n');

for l = lmin:lmax
    fprintf(' %d   ',l); 
    for deg = degmin:degmax
        fname = sprintf('Data/Thick_ring_level%d_degree%d',l,deg);
        load(fname)
        rhs = randn(size(A,1),1);

        % 1. Fast Diagonalization (FD) preconditioner
        [U, Lambda] = setup_fd(knots, degree, drchlt_sides);
        [sol,flag,relres,Its_fd] = pcg(A, rhs, tol, maxit, @(x)apply_fd(x,U,Lambda));
        fprintf('  %d',Its_fd);

        % 2. Space-split IFFD preconditioner
        prec = setup_iffd(knots,degree,drchlt_sides);
        [sol,flag,relres,Its_iffd] = pcg(A, rhs, tol, maxit, @(x)apply_iffd(x,prec,degree));
        fprintf('/%d',Its_iffd);
    end
    fprintf('\n')
end