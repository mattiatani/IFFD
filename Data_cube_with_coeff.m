% DATA_CUBE_WITH_COEFF
% Generates stiffness matrices for the 3D Poisson problem on the unit cube
% with coefficient kappa(x,y,z) = 1 + delta*sin(pi*x)*sin(pi*y)*sin(pi*z),
% discretized with B-splines

clear;

% problem and benchmark parameters
geometry   = geo_load ('geo_cube.txt');
drchlt_sides = [3 6];
delta_vec = [1 10 100 1000]; % vector of delta parameters
lmin = 3; lmax = 4;          % Refinement levels (nsub = 2^l per direction)
degmin = 2; degmax = 3;      % Spline degrees

if ~isfolder('Data')
    mkdir('Data');
end

delta_vec_mod = [delta_vec(1) diff(delta_vec)];

for l = lmin:lmax
    for deg = degmin:degmax
        nsub       = [2^l 2^l 2^l];       % Number of subdivisions
        degree     = [deg deg deg];       % Degree of the splines
        regularity = [deg-1 deg-1 deg-1]; % Regularity of the splines
        nquad      = [deg+1 deg+1 deg+1]; % Points for the Gaussian quadrature rule
        [knots, zeta] = kntrefine (geometry.nurbs.knots, nsub-1, degree, regularity);
        rule     = msh_gauss_nodes (nquad);
        [qn, qw] = msh_set_quad_nodes (zeta, rule);
        msh      = msh_cartesian (zeta, qn, qw, geometry);
        space    = sp_bspline (knots, degree, msh);
        [~,drchlt_dofs] = sp_drchlt_l2_proj(space, msh, @(x,y,z,ind)zeros(size(x)), drchlt_sides);
        int_dofs = setdiff (1:space.ndof, drchlt_dofs);
        
        % Assemble delta-independent stiffness components once: A(delta) = A0 + delta * A1
        A = op_gradu_gradv_tp(space, space, msh, @(x,y,z)ones(size(x)));
        B = op_gradu_gradv_tp(space, space, msh, @(x,y,z)sin(pi*x).*sin(pi*y).*sin(pi*z));
        A = A(int_dofs, int_dofs);
        B = B(int_dofs, int_dofs);
        for k = 1:length(delta_vec)
            A = A+delta_vec_mod(k)*B;
            
            % save problem data
            % GNU Octave does not support -v7.3; use -v7 instead (saved variables must be < 2 GB)
            fname = sprintf('Cube_with_coeff_level%d_degree%d_delta%g.mat', l,deg,delta_vec(k));
            if exist('OCTAVE_VERSION', 'builtin') 
                save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7');
            else
                save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7.3');
            end
        end
    end
end