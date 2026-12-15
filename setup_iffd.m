function [prec, diag_prec] = setup_iffd(knots, degree, drchlt_sides, opt)
% SETUP_IFFD Setup of the d-dimensional space-split IFFD preconditioner.
%
% Syntax:
%   prec = setup_iffd(knots, deg, drchlt_sides)
%   [prec, diag_prec] = setup_iffd(knots, deg, drchlt_sides, 'scaling')
%
% Inputs:
%   knots        : 1 x d cell array of open knot vectors in each direction
%   degree       : 1 x d vector of spline degrees
%   drchlt_sides : vector of GeoPDEs boundary side indices with Dirichlet BCs
%   opt          : optional string 'scaling' to also compute the diagonal of the
%                  parametric stiffness matrix
%
% Outputs:
%   prec         : struct containing preconditioner data:
%                  .Vreg      - 1 x d cell array of regular-subspace bases (n_k x n_reg,k)
%                  .Vout_Uout - 1 x d cell array of M-orthonormal outlier eigenvectors (n_k x n_out,k)
%                  .norms     - 1 x d cell array of M-norms for regular modes (n_reg,k x 1)
%                  .Lambda    - d-dimensional array (n_1 x ... x n_d) of eigenvalues
%                  .D         - 1 x d cell array of directional Dirichlet boundary flags
%   diag_prec    : column vector (prod(n) x 1) containing the diagonal of the
%                  parametric stiffness matrix (empty if 'scaling' is omitted)

d = numel(knots);
assert(d >= 2, 'setup_iffd requires dimension d >= 2.');
assert(numel(degree) == d, 'Length of deg must match numel(knots).');

if nargin < 4 || isempty(opt)
    compute_scaling = false;
elseif strcmp(opt, 'scaling')
    compute_scaling = true;
    diag_K = cell(1, d);
    diag_M = cell(1, d);
else
    error('Invalid fourth argument: omit or pass ''scaling''.');
end

Vreg      = cell(1, d);
Vout_Uout = cell(1, d);
norms     = cell(1, d);
Lambda_1d = cell(1, d);
D         = cell(1, d);
n         = zeros(1, d);

for k = 1:d

    % 1D boundary conditions
    D{k} = find(ismember([2*k - 1, 2*k], drchlt_sides)) - 1;

    % Assemble 1D stiffness and mass matrices and apply Dirichlet BCs
    [K, M] = assemble_1d_matrices(knots{k}, degree(k));
    if ismember(0, D{k})
        K = K(2:end, 2:end);
        M = M(2:end, 2:end);
    end
    if ismember(1, D{k})
        K = K(1:end-1, 1:end-1);
        M = M(1:end-1, 1:end-1);
    end
    n(k) = size(M, 1);

    if compute_scaling
        diag_K{k} = full(diag(K));
        diag_M{k} = full(diag(M));
    end

    % Space splitting into regular and M-orthogonal outlier subspaces
    [Vreg_loc, Vout_loc] = space_split(knots{k}, degree(k), M, D{k});
    Vreg{k} = Vreg_loc;

    % Regular subspace: evaluate Ureg = Vreg_loc * Qreg via fast transform
    n_reg = size(Vreg_loc, 2);
    Ureg = apply_Ureg(eye(n_reg), degree(k), D{k});
    norms{k} = sqrt(diag(Ureg'*Vreg_loc'*M*Vreg_loc*Ureg));
    Ureg = Ureg ./ norms{k}';
    Lambda_reg = diag(Ureg'*Vreg_loc'*K*Vreg_loc*Ureg);

    % Outlier subspace: small generalized eigenvalue problem + M-normalization
    n_out = size(Vout_loc, 2);
    if n_out > 0
        K_out = full(Vout_loc' * K * Vout_loc);
        M_out = full(Vout_loc' * M * Vout_loc);
        [Uout, Lambda_out] = eig(0.5*(K_out+K_out'), 0.5*(M_out+M_out'), 'vector');

        Vout_U = Vout_loc * Uout;
        out_norms = sqrt(diag(Vout_U' * M * Vout_U));
        Vout_Uout{k} = Vout_U ./ out_norms';
    else
        Vout_Uout{k} = zeros(n(k), 0);
        Lambda_out = zeros(0, 1);
    end

    Lambda_1d{k} = [Lambda_reg; Lambda_out];
end

% Assemble d-dimensional eigenvalue tensor Lambda(i_1,...,i_d) = sum_k Lambda_1d{k}(i_k)
Lambda = zeros(n);
for k = 1:d
    shape = ones(1, d);
    shape(k) = n(k);
    Lambda = Lambda + reshape(Lambda_1d{k}, shape);
end

% Pack outputs into prec
prec.Vreg      = Vreg;
prec.Vout_Uout = Vout_Uout;
prec.norms     = norms;
prec.Lambda    = Lambda;
prec.D         = D;

if compute_scaling
    diag_prec = 0;
    for k = 1:d
        term = 1;
        for j = 1:d
            if j == k
                term = kron(diag_K{j}, term);
            else
                term = kron(diag_M{j}, term);
            end
        end
        diag_prec = diag_prec + term;
    end
else
    diag_prec = [];
end

end

function [Vreg,Vout] = space_split(knots,deg,Mass,D)

n = length(knots)-deg-1-length(D);%total number of dofs
if deg == 1 
    Vreg = speye(n); 
    Vout = sparse(n, 0); 
    return; 
end
nel = numel(unique(knots))-1; % number of elements
h = 1/nel; % mesh size (assumed uniform)
assert(nel >= deg,'The number of elements must be greater or equal than the degree');

% construct a basis for the smooth space
smooth_knots = [zeros(1, deg), linspace(0, 1, nel + 1), ones(1, deg)]; % knot vector for the smooth space
ns = nel + deg - length(D); % dimension of the smooth space

% left extreme
extended_knots_left = linspace(-h*deg,h*deg,2*deg+1); 
ml = deg - ismember(0,D); % number of rows of Vreg,L
nl = floor((deg+1-ismember(0,D))/2); % number columns of Vreg,L
kl = ml-nl; % number of columns of Vout,L
points_left = smooth_knots(deg+1+ismember(0,D):2*deg); % choose as interpolation points the first ml nodes (arbitrary choice)
Bext_l = eval_bspline_basis(extended_knots_left,deg+1,points_left);
Bext_l = Bext_l(:,end-((nl-1):-1:0))+(-1)^ismember(0,D)*Bext_l(:,nl:-1:1);% ml x nl matrix: points on rows, functions to be interpolated on columns
if mod(deg, 2) == 1 && ~ismember(0,D)
    Bext_l(:, 1) = 0.5 * Bext_l(:, 1); % with neumann b.c. and odd degree, the first basis function is added to itself in the above formula, so it is halved
end
Bl = eval_bspline_basis(smooth_knots(1:2*deg+1),deg+1,points_left); % ml x deg matrix: points on rows, interpolating functions on columns
if ismember(0,D)
    Bl = Bl(:,2:end); % remove first columns, Bl is (deg-1)x(deg-1): 
end
Vreg_l = Bl\Bext_l; % ml x nl coordinate matrix

% right extreme
extended_knots_right = linspace(1-h*deg,1+h*deg,2*deg+1); 
mr = deg - ismember(1,D); % number of rows of Vreg,R
nr = floor((deg+1-ismember(1,D))/2); % number columns of Vreg,R
kr = mr-nr; % number of columns of Vout,R
points_right = smooth_knots(end-2*deg+1:end-deg-ismember(1,D)); % choose as interpolation points the last ml nodes (arbitrary choice)
Bext_r = eval_bspline_basis(extended_knots_right,deg+1,points_right);
Bext_r = Bext_r(:,1:nr)+(-1)^ismember(1,D)*Bext_r(:,end:-1:end-nr+1); % mr x nr matrix: points on rows, functions to be interpolated on columns
if mod(deg, 2) == 1 && ~ismember(1,D) 
    Bext_r(:, end) = 0.5 * Bext_r(:, end); % with neumann b.c. and odd degree, the last basis function is added to itself in the above formula, so it is halved
end
Br = eval_bspline_basis(smooth_knots(end-2*deg:end),deg+1,points_right); % mr x deg matrix: points on rows, interpolating functions on columns
if ismember(1,D)
    Br = Br(:,1:end-1); % remove the last column, Br is (deg-1)x(deg-1): 
end
Vreg_r = Br\Bext_r; % mr x nr coordinate matrix

% construct a basis for the regular subspace, whose dimension id nreg = n-kl-kr
Vreg = [Vreg_l sparse(ml,ns-nl-kl-kr); sparse(ns-ml-mr,nl) speye(ns-ml-mr) sparse(ns-ml-mr,nr); sparse(mr,ns-nr-kr-kl) Vreg_r];

% construct a basis for the outlier space, orthogonal to the regular one
[Ql,~] = qr(Vreg_l);
Vout_l = Ql(:,nl+1:end);
[Qr,~] = qr(Vreg_r);
Vout_r = Qr(:,nr+1:end);
Sout = [Vout_l sparse(ml,kr); sparse(ns-ml-mr,kl+kr); sparse(mr,kl) Vout_r];

% embed the smooth space into the given spline space
int_knots = knots(deg+2:end-deg-1);
new_knots = int_knots(diff(int_knots) == 0); % knots added to switch from smooth space to full space
if ~isempty(new_knots)

    % easy version: O(ns*n^2) cost
    % C = bspkntins(deg,eye(nel + deg),smooth_knots,new_knots)'; % coordinate matrix of the smooth space (including boundary functions)
    % C = C(1+ismember(0,D):end-ismember(1,D),1+ismember(0,D):end-ismember(1,D)); % take into account b.c.. Now C is n x ns
    % [Q,R] = qr(C); % Q is n x n, and its last columns are a basis for the kernel of C^T
    % Vreg = sparse(C*Vreg);
    % Sout = [Q(:,1:ns)*(R(1:ns,:)'\Sout) Q(:,ns+1:end)];

    % OPTIMIZED VERSION
    % Smooth B-splines (before BC removal) whose open support contains at least one new knot
    split_idx = find(arrayfun(@(j) any(new_knots > smooth_knots(j) & new_knots < smooth_knots(j + deg + 1)), 1:(nel + deg)));

    % Smooth B-splines (before BC removal) whose shape is unaffected by knot insertion
    unchanged_idx = setdiff(1:(nel + deg), split_idx);

    % Index shift in the refined basis due to new knots inserted at or before the start of each unchanged B-spline
    shift = arrayfun(@(j) sum(new_knots <= smooth_knots(j)), unchanged_idx);

    % Compute knot-insertion columns only for the split B-splines: O(p^2 * n * |new_knots|)
    E_split = zeros(length(split_idx), nel + deg);
    E_split(sub2ind(size(E_split), 1:length(split_idx), split_idx)) = 1;
    C_split = sparse(bspkntins(deg, E_split, smooth_knots, new_knots)');

    % Assemble full sparse C (placing 1s on shifted unchanged entries) and restrict to active DOFs
    m_full = length(knots) - deg - 1;
    C = sparse(unchanged_idx + shift, unchanged_idx, 1, m_full, nel + deg);
    C(:, split_idx) = C_split;
    C = C(1 + ismember(0, D) : end - ismember(1, D), 1 + ismember(0, D) : end - ismember(1, D));

    Vreg = C * Vreg;
    
    % Split unmodified (identity) vs. modified (active) rows and columns
    act_smooth = (1 + ismember(0, D)) : (nel + deg - ismember(1, D));
    id_c = find(ismember(act_smooth, unchanged_idx));
    [id_r, ~] = find(C(:, id_c));
    act_c = setdiff(1:ns, id_c);
    act_r = setdiff(1:n, id_r);

    % QR only on the small local block C_loc: O(p^3 * |new_knots|^3)
    mc = length(act_c);
    [Qloc, Rloc] = qr(full(C(act_r, act_c)));

    Y = sparse(n, size(Sout, 2));
    Y(id_r, :)  = Sout(id_c, :);
    Y(act_r, :) = Qloc(:, 1:mc) * (Rloc(1:mc, :)' \ full(Sout(act_c, :)));

    K = sparse(n, size(Qloc, 2) - mc);
    K(act_r, :) = Qloc(:, mc + 1 : end);

    Sout = [Y, K];
end

Vout = Mass\Sout;

end

function B = eval_bspline_basis(t, order, x)
% Evaluates all B-spline basis functions of degree order-1 on knot vector t at
% points x (alternative to spcol)

deg = order - 1;
t = t(:)';
x = x(:);
m = length(t);
nx = length(x);

% Degree-0 B-splines: B(i, j) = B_{j,0}(x_i)
B = double(x >= t(1:end-1) & x < t(2:end));

% Right endpoint convention (matches spcol for deg >= 1)
last_span = find(t(1:end-1) < t(2:end), 1, 'last');
if ~isempty(last_span)
    at_end = (x == t(end));
    if any(at_end)
        B(at_end, :) = 0;
        B(at_end, last_span) = 1;
    end
end

% Cox-de Boor recursion for degrees k = 1, ..., deg
for k = 1:deg
    n_cur = m - k - 1;
    B_next = zeros(nx, n_cur);
    for j = 1:n_cur
        d1 = t(j + k) - t(j);
        if d1 > 0
            B_next(:, j) = B_next(:, j) + ((x - t(j)) / d1) .* B(:, j);
        end
        d2 = t(j + k + 1) - t(j + 1);
        if d2 > 0
            B_next(:, j) = B_next(:, j) + ((t(j + k + 1) - x) / d2) .* B(:, j + 1);
        end
    end
    B = B_next;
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