% DATA_PLATE_WITH_HOLE
% Generates stiffness matrices for the 2D Poisson problem on a quarter
% plate with a circular hole, discretized with B-splines

clear;

% problem and benchmark parameters
geometry = geo_load ('geo_plate_with_hole.txt');
drchlt_sides = [1 2 3 4];
lmin = 4; lmax = 6;     % Refinement levels (nsub = 2^l per direction)
degmin = 2; degmax = 4; % Spline degrees

if ~isfolder('Data')
    mkdir('Data');
end

for l = lmin:lmax
    for deg = degmin:degmax
        nsub       = [2^(l-1) 2^l]; % Number of subdivisions (anisotropic refinement takes into account the geometry)
        degree     = [deg deg];     % Degree of the splines
        regularity = [deg-1 deg-1]; % Regularity of the splines
        nquad      = [deg+1 deg+1]; % Points for the Gaussian quadrature rule
        [knots, zeta] = kntrefine (geometry.nurbs.knots, nsub-1, degree, regularity);
        rule     = msh_gauss_nodes (nquad);
        [qn, qw] = msh_set_quad_nodes (zeta, rule);
        msh      = msh_cartesian (zeta, qn, qw, geometry);
        space    = sp_bspline (knots, degree, msh);
        
        A = op_gradu_gradv_tp(space, space, msh, @(x,y) ones(size(x)));
        [~,drchlt_dofs] = sp_drchlt_l2_proj(space, msh, @(x, y, ind) zeros (size (x)), drchlt_sides);
        int_dofs = setdiff (1:space.ndof, drchlt_dofs);
        A = A(int_dofs,int_dofs);

        % save problem data
        % GNU Octave does not support -v7.3; use -v7 instead (saved variables must be < 2 GB)
        fname = sprintf('Plate_with_hole_level%d_degree%d.mat', l,deg);
        if exist('OCTAVE_VERSION', 'builtin') 
            save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7');
        else
            save(fullfile('Data', fname), 'A', 'drchlt_sides', 'degree', 'knots', '-v7.3');
        end 
    end
end