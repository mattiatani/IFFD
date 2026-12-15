% DATA_THICK_RING
% Generates stiffness matrices for the 3D Poisson problem (-Delta u = f) on a thick
% cylindrical ring, discretized with B-splines and mixed Dirichlet/Neumann BCs

clear;

% problem and benchmark parameters
geometry   = geo_load ('geo_thick_ring.txt');
drchlt_sides = 5;
lmin = 3; lmax = 4;     % Refinement levels (nsub = 2^l per direction)
degmin = 2; degmax = 3; % Spline degrees

if ~isfolder('Data')
    mkdir('Data');
end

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
        
        A = op_gradu_gradv_tp(space, space, msh, @(x, y, z) ones(size(x)));
        [~,drchlt_dofs] = sp_drchlt_l2_proj (space, msh, @(x, y, z, ind) zeros(size(x)), drchlt_sides);
        int_dofs = setdiff (1:space.ndof, drchlt_dofs);
        A = A(int_dofs, int_dofs);
        
        % save problem data
        % GNU Octave does not support -v7.3; use -v7 instead (saved variables must be < 2 GB)
        fname = sprintf('Thick_ring_level%d_degree%d.mat', l,deg);
        if exist('OCTAVE_VERSION', 'builtin') 
            save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7');
        else
            save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7.3');
        end
    end
end