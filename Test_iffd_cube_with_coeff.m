% TEST_IFFD_CUBE_WITH_COEFF
% Benchmarks unscaled vs. diagonally scaled IFFD-preconditioned CG on the
% the 3D Poisson problem on the unit cube with variable coefficient
% kappa(x,y,z) = 1 + delta*sin(pi*x)*sin(pi*y)*sin(pi*z), for different
% spline degrees, dyadic refinement levels and values of delta

clear;

% Benchmark parameters
lmin = 3;   lmax = 4;                % Refinement levels (must match generated Data/*.mat)
degmin = 2; degmax = 3;              % Spline degrees
delta_vec = [1 10 100 1000];         % Values of delta
tol   = 1e-8;                        % Relative residual tolerance for PCG
maxit = 500;                         % Maximum PCG iterations

fprintf('\n CG + uscaled / scaled IFFD Its (tol = %.0e)\n',tol);
for deg=degmin:degmax
    fprintf('          p = %d \n',deg); 
    fprintf('l/delta'); 
    for delta = delta_vec
        fprintf('   %g ',delta);
    end
    fprintf('\n-----------------------------------\n');
    for l = lmin:lmax
        fprintf(' %d    ',l); 
        for delta = delta_vec
            fname = sprintf('Data/Cube_with_coeff_level%d_degree%d_delta%g.mat',l,deg,delta);
            load(fname)
            rhs = randn(size(A,1),1);

            % Setup IFFD preconditioner and extract parametric stiffness diagonal
            [prec,diag_prec] = setup_iffd(knots,degree,drchlt_sides,'scaling');
            
            % 1. Unscaled IFFD preconditioner
            [sol,flag,relres,Its_unscaled] = pcg(A, rhs, tol, maxit,@(x)apply_iffd(x,prec,degree));
            fprintf('  %d',Its_unscaled);
            
            % 2. Diagonally scaled IFFD preconditioner: D^{1/2} * P_IFFD^{-1} * D^{1/2}
            Dsqrt = sqrt(diag_prec./full(diag(A)));
            [sol,flag,relres,Its_scaled] = pcg(A, rhs, tol, maxit,@(x)Dsqrt.*apply_iffd(Dsqrt.*x,prec,degree));
            fprintf('/%d',Its_scaled);
        end
        fprintf('\n')
    end
    fprintf('\n')
end