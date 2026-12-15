================================================================================
The Isogeometric Fast Fourier-based Diagonalization (IFFD) Method
================================================================================

This repository provides a MATLAB / GNU Octave implementation of the
Isogeometric Fast Fourier-based Diagonalization (IFFD) preconditioner and the
exact Fast Diagonalization (FD) solver for d-dimensional isogeometric
discretizations, reproducing the numerical experiments presented in:

  M. Montardini, S. Takacs, M. Tani,
  "The Isogeometric Fast Fourier-based Diagonalization method",
  arXiv:2512.20269, 2025.
  https://arxiv.org/abs/2512.20269


1. REQUIREMENTS
--------------------------------------------------------------------------------
- MATLAB (R2019b or later recommended) or GNU Octave (7.0 or later)
- GeoPDEs (https://rafavzqz.github.io/geopdes/), including the NURBS toolbox

Note: No commercial MATLAB toolboxes are required. Make sure GeoPDEs and the 
NURBS toolbox are added to your path before running any script. If using GNU 
Octave, load the required packages before running the scripts: 
  pkg load nurbs geopdes



2. REPOSITORY STRUCTURE
--------------------------------------------------------------------------------

Preconditioner & Solver Routines:
  
  setup_iffd.m            Sets up the d-dimensional IFFD preconditioner (prec),
                          including the local space_split routine and optional
                          'scaling' output (diag_prec) for diagonal scaling.
  apply_iffd.m            Applies the IFFD preconditioner z = P_IFFD^{-1} r
                          using fast discrete sine/cosine transforms.
  apply_Ureg.m            Applies the regular-subspace fast transform (or its
                          adjoint 'adjoint') via FFT-based DST/DCT (types I-IV).
  setup_fd.m              Sets up the exact d-dimensional Fast Diagonalization
                          preconditioner via univariate generalized eigenvalue
                          problems.
  apply_fd.m              Applies the exact FD preconditioner z = P_FD^{-1} r.


Data Generation Scripts:
  (Assemble the stiffness matrices and save them to the Data/ directory,
   which is created automatically if it does not exist.)
  
  Data_plate_with_hole.m  2D Poisson problem on a quarter plate with a circular
                          hole (full Dirichlet BCs).
  Data_thick_ring.m       3D Poisson problem on a thick cylindrical ring
                          (mixed Dirichlet/Neumann BCs).
  Data_cube_with_coeff.m  3D diffusion problem on the unit cube [0, 1]^3 with
                          variable coefficient
                          kappa(x,y,z) = 1 + delta*sin(pi*x)*sin(pi*y)*sin(pi*z)
                          and mixed BCs.


Benchmark Scripts:
  (Except for Test_iffd_param.m, all benchmark scripts require generating the 
   data first using the data generation scripts above.)

  Test_iffd_param.m            Evaluates h- and p-robustness of IFFD on the
                               parametric domain [0, 1]^d (matrix-free).
  Test_iffd_thick_ring.m       Compares Exact FD vs. IFFD preconditioned CG
                               iterations on the 3D thick ring.
  Test_iffd_plate_with_hole.m  Compares Exact FD vs. IFFD preconditioned CG
                               iterations on the 2D plate with a hole. (C0 line)
  Test_iffd_cube_with_coeff.m  Compares unscaled vs. diagonally scaled IFFD
                               preconditioned CG iterations on the 3D
                               variable-coefficient cube.


3. REPRODUCING THE EXPERIMENTS
--------------------------------------------------------------------------------

1) Parametric domain test (no precomputed data required):
     Test_iffd_param

2) Physical domain tests (generate the matrices first, then run the
   corresponding test script):

     % 2D plate with a hole
     Data_plate_with_hole
     Test_iffd_plate_with_hole

     % 3D thick ring
     Data_thick_ring
     Test_iffd_thick_ring

     % 3D cube with variable coefficient
     Data_cube_with_coeff
     Test_iffd_cube_with_coeff

Adjust lmin, lmax, degmin, and degmax according to your preferences and hardware,
keeping them aligned between Data_*.m and Test_*.m.


4. QUICK USAGE EXAMPLE
--------------------------------------------------------------------------------
  % Setup IFFD preconditioner (with optional diagonal scaling)
  [prec, diag_prec] = setup_iffd(knots, degree, drchlt_sides, 'scaling');

  % Unscaled PCG
  x = pcg(A, rhs, 1e-8, 500, @(v) apply_iffd(v, prec, degree));

  % Diagonally scaled PCG
  Dsqrt = sqrt(diag_prec ./ full(diag(A)));
  x_scaled = pcg(A, rhs, 1e-8, 500, @(v) Dsqrt .* apply_iffd(Dsqrt .* v, prec, degree));
