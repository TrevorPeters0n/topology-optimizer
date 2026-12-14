# Theory

Derivations behind the code, in the order the computation runs. Units: mm, N,
MPa, so stiffness is N/mm and compliance/energy is N·mm. Each section names the
file that implements it. Sections for milestones 5–6 (stress) are added when
that code exists.

Notation: `ρ` or `x` design variable per voxel, `x̃` filtered, `x̄` projected
("physical") density, `u` nodal displacements, `f` nodal forces, `K` stiffness
matrix, `h` voxel edge length.

---

## 1. The 8-node trilinear hexahedron (`src/core/element.cpp`)

### 1.1 Weak form

Linear elasticity: find `u` with `∇·σ + b = 0`, `σ = D ε`, `ε = ½(∇u + ∇uᵀ)`.
Multiply by a test displacement `v`, integrate by parts:

    ∫_Ω ε(v)ᵀ D ε(u) dΩ = ∫_Γ vᵀ t dΓ        for all admissible v

In Voigt notation `ε = [ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]ᵀ` with engineering
shear strains `γ_ij = 2ε_ij`, and for an isotropic material

    D = | λ+2μ  λ     λ     0 0 0 |      λ = Eν / ((1+ν)(1−2ν))
        | λ     λ+2μ  λ     0 0 0 |      μ = E / (2(1+ν))
        | λ     λ     λ+2μ  0 0 0 |
        | 0     0     0     μ 0 0 |
        | 0     0     0     0 μ 0 |
        | 0     0     0     0 0 μ |

### 1.2 Shape functions

On a cube of edge `h` with natural coordinates `ξ = (ξ₁,ξ₂,ξ₃) ∈ [0,1]³`, local
node `m` sits at corner `c = (m&1, (m>>1)&1, m>>2)` and has

    N_m(ξ) = Π_a  [ c_a ξ_a + (1 − c_a)(1 − ξ_a) ]

`u(ξ) = Σ_m N_m u_m`. Because `x = h ξ`, `∂N/∂x_a = (1/h) ∂N/∂ξ_a`. The
strain-displacement matrix `B` (6×24) stacks, for each node, the block

    | ∂N/∂x   0       0     |
    | 0       ∂N/∂y   0     |
    | 0       0       ∂N/∂z |
    | ∂N/∂y   ∂N/∂x   0     |
    | 0       ∂N/∂z   ∂N/∂y |
    | ∂N/∂z   0       ∂N/∂x |

so that `ε = B u_e`.

### 1.3 Element stiffness and how it scales

    K_e = ∫_cube Bᵀ D B dV = h³ ∫_[0,1]³ Bᵀ D B dξ

`B` carries a factor `1/h` and `D` a factor `E`, so

    K_e = E · h · KE0(ν)

where `KE0` is the matrix for a unit cube with unit modulus. That is why the
code stores one 24×24 matrix and one number `E_e·h` per voxel.

The integrand is a polynomial of degree 2 in each `ξ_a` (each `∂N/∂ξ_a` is
degree ≤ 1 in the other two coordinates and constant in its own), and 2-point
Gauss quadrature integrates degree 3 exactly, so 2×2×2 Gauss points
`ξ = ½ ± 1/(2√3)` with weight ⅛ each give `KE0` exactly.

### 1.4 What the element can and cannot represent

The basis contains `{1, x, y, z}` in each displacement component, so it
reproduces rigid motions and constant-strain states exactly: the patch test
(`tests/test_patch.cpp`). It cannot represent pure bending without parasitic
shear ("shear locking"): a beam meshed with few elements through its thickness
is too stiff. The cantilever convergence table quantifies this; it is the main
reason thin members need ≥ 3–4 voxels across.

---

## 2. Discrete problem

Assembling the elements gives `K(ρ) u = f`. A fixed support sets selected
displacement components to zero. With `M` the diagonal 0/1 matrix that zeroes
fixed DOFs, the code solves

    ( M K M + (I − M) ) u = M f

which is symmetric positive definite, leaves the free equations unchanged and
gives `u = 0` on the fixed DOFs.

A total force `F` on a face is applied as a uniform traction `t = F/A`. The
consistent nodal load is `f_n = ∫ N_n t dΓ`, which on a regular grid is
`t ×` (tributary area): interior face nodes get `h²`, edge nodes `h²/2`, corner
nodes `h²/4`.

Voxels outside the part have zero stiffness. A node touched only by such voxels
has an all-zero row; it is treated as fixed. Design voxels at ρ = 0 keep the
small modulus `E_min = 10⁻⁹ E₀`, so `K` stays positive definite on the part.

---

## 3. Solver (`src/gpu/kernels.cu`, `src/gpu/solver.cpp`)

### 3.1 Matrix-free operator

`y = K x` is evaluated per node `n` by gathering from its (up to) 8 voxels:

    y_n = Σ_{e ∋ n} (E_e h) · KE0[rows of n in e] · x_e

Each thread writes only its own node, so there are no write conflicts. Memory
is one float per voxel for `E_e h` plus the vectors; `K` is never stored. An
assembled matrix would need 81 non-zeros per row: about 4 GB at 2 M voxels.

### 3.2 Conjugate gradients with a preconditioner

For SPD `A` and SPD preconditioner `B ≈ A⁻¹`, PCG minimises the energy-norm
error over the Krylov space of `BA`:

    r₀ = f − A u₀;  z₀ = B r₀;  p₀ = z₀
    α = (rᵀz)/(pᵀAp);  u += α p;  r −= α A p
    z = B r;  β = (r_newᵀ z_new)/(r_oldᵀ z_old);  p = z + β p

The error contracts per iteration by at most `(√κ − 1)/(√κ + 1)` with
`κ = cond(BA)`. Unpreconditioned, `κ ∝ h⁻²` and grows with the stiffness
contrast, so iteration counts explode on fine grids. Multigrid as `B` makes `κ`
nearly independent of `h`. CG requires `B` to be a *fixed symmetric positive
definite linear operator*; every choice below is made to keep that true.

### 3.3 Smoother: Chebyshev iteration on the Jacobi-scaled operator

With `D = diag(A)`, a polynomial smoother applies `x ← x + q(D⁻¹A) D⁻¹ r`.
Chebyshev polynomials are the optimal choice for damping all error components
with eigenvalues of `D⁻¹A` in an interval `[λ_lo, λ_hi]`. With
`θ = (λ_hi + λ_lo)/2`, `δ = (λ_hi − λ_lo)/2`, `σ = θ/δ`:

    d₀ = (1/θ) D⁻¹ r₀,   ρ₀ = 1/σ
    x_{k+1} = x_k + d_k
    r_{k+1} = b − A x_{k+1}
    ρ_{k+1} = 1 / (2σ − ρ_k)
    d_{k+1} = ρ_{k+1} ρ_k d_k + (2 ρ_{k+1}/δ) D⁻¹ r_{k+1}

It needs no dot products (good on a GPU) and, being a fixed polynomial in
`D⁻¹A`, it is a symmetric linear operator.

**Upper eigenvalue bound without power iteration.** It needs `λ_hi ≥ λ_max(D⁻¹A)`;
if the bound is violated the smoother diverges. Here a rigorous,
density-independent bound exists. The assembled matrix and its diagonal are

    K = Σ_e s_e Pₑᵀ KE0 Pₑ,      D = Σ_e s_e Pₑᵀ D0 Pₑ,     s_e = E_e h ≥ 0

where `Pₑ` picks the element's 24 DOFs and `D0 = diag(KE0)` (the diagonal of an
assembled matrix is the assembly of the element diagonals). Let
`λ₀ = λ_max(D0⁻¹ KE0)`, i.e. `vᵀ KE0 v ≤ λ₀ vᵀ D0 v` for every `v`. Then for
any global vector `x`,

    xᵀKx = Σ_e s_e (Pₑx)ᵀ KE0 (Pₑx) ≤ λ₀ Σ_e s_e (Pₑx)ᵀ D0 (Pₑx) = λ₀ xᵀDx

so `λ_max(D⁻¹K) ≤ λ₀`. Fixing DOFs only restricts `x` to a subspace, so the
bound survives boundary conditions, and the same `KE0` is used on every
multigrid level. `λ₀` comes from one 24×24 eigenvalue problem
(`jacobiEigenBound`). The lower end is `λ_lo = λ_hi / chebRatio`; modes below
it are the smooth ones the coarse grid handles. `chebRatio` is a performance
knob, not a correctness one: the Chebyshev residual polynomial has magnitude
< 1 on all of `(0, λ_hi]`, so the smoother never amplifies anything.

`chebRatio` was 4 until it was measured (`tests/diag_smoother.cpp`, sample
bracket at 0.5 mm, both load cases from a cold start): 79 → 63 PCG iterations
mid-run (p = 2.75) and 144 → 120 late in the run (β = 16) with ratio 30, and
6 instead of 8 iterations per solve on the dense 128 × 64 × 64 cantilever. A
wider interval damps more of the intermediate spectrum per sweep, which matters
here because high modulus contrast (void voxels at E_min) spreads the spectrum
of `D⁻¹A`. Raising the degree from 3 to 4 or 6 saves iterations but not time.
The default is now 30, the value commonly used for Chebyshev multigrid
smoothers.

### 3.4 Geometric multigrid V-cycle

Smoothing removes oscillatory error quickly but smooth error slowly; smooth
error is represented well on a grid with voxels twice as large, where it is
again oscillatory. One V-cycle for `A x = b` on level `l`:

    x  = S(b)                    pre-smooth from zero
    r  = b − A x
    b' = Pᵀ r                    restrict
    x' = Vcycle(l+1, b')         coarse correction (direct solve on the last level)
    x += P x'                    prolong
    x  = x + S(b − A x)          post-smooth

- **Prolongation `P`**: trilinear interpolation. A fine node coinciding with a
  coarse node copies it; one in the middle of a coarse edge/face/cell averages
  2/4/8 coarse nodes.
- **Restriction `Pᵀ`**: the transpose. Using exactly `Pᵀ` (no extra scaling)
  and the same smoother before and after makes the V-cycle symmetric.
- **Coarse operator**: rediscretization with coarse modulus = mean of the 8
  children, i.e. coarse `E·h` = ¼ Σ children `E·h` (mean modulus × doubled
  edge). For uniform material this equals the Galerkin operator `PᵀKP` exactly,
  because the coarse trilinear space is a subspace of the fine one. For
  non-uniform material it is an approximation; that only affects the
  convergence rate, since PCG still solves the fine system.
- **Coarse supports**: a coarse DOF is fixed if any of the 27 fine nodes around
  it is fixed. This can over-constrain the coarse problem slightly but never
  leaves it singular.
- **Coarsest level**: sparse Cholesky in double on the CPU (Eigen), refactorized
  when the densities change.

Positive definiteness of the V-cycle as a preconditioner follows from the
smoother being convergent in the energy norm, which §3.3 guarantees.

### 3.5 Precision

**What was planned and what the tests showed.** The plan was float32 vectors
with double-precision dot products. That failed validation, and the way it
failed is worth understanding.

Evaluating a residual `f − K u` in floating point with unit round-off `ε` has
an error of about `ε ‖K‖ ‖u‖`, and `‖K‖‖u‖ / ‖f‖` can be as large as the
condition number `κ(K)`. So the *relative* residual cannot be computed, and
therefore not reduced, below roughly `ε κ`. For elasticity `κ ~ (L/h)²` in
general, multiplied by `(L/t)²` for a member of length `L` and thickness `t`
in bending. For the test beam (`L/h = 256`, `L/t = 8`) that is `κ ~ 4·10⁶`,
and with `ε = 6·10⁻⁸` the floor is `~0.2`. Measured in float32:

| elements through thickness | true relative residual | tip deflection error |
|---:|---:|---:|
| 8  | 7.7e-3 | +0.4 % |
| 16 | 2.3e-2 | +4.6 % |
| 32 | 7.6e-2 | +21.8 % |

while CG's own recursively updated residual `r ← r − αKp` happily reported
`10⁻⁶`: that recursion never looks at `u` again, so it converges even when `u`
has stopped improving. Topology-optimized parts are made of slender members,
so this is the normal case, not a corner case.

**What the code does now: mixed precision.**

- The CG iteration is in double: `u`, `f`, the residual, the search direction
  and the one operator application per iteration (`ε = 10⁻¹⁶`, floor `~10⁻¹⁰`
  for the beam above).
- The multigrid V-cycle, which is ~85 % of the arithmetic, stays in float32.
  It only has to be an approximate inverse: PCG converges for any fixed SPD
  preconditioner, and float round-off inside it perturbs the preconditioner
  slightly instead of the answer.
- Per-voxel fields (densities, moduli, sensitivities) are float32. The modulus
  being stored in float means the problem solved differs from the intended one
  by a relative `10⁻⁷` in each `E_e`: a perturbation of the data, not an
  accumulating solver error.
- Element energies `u_eᵀ KE0 u_e` are evaluated in double from the double `u`;
  they are small differences of large terms when an element moves almost
  rigidly.
- The true residual `f − Ku` is recomputed in double at exit and reported next
  to the recursive one.

With this the mixed-precision results match a full-double build to all printed
digits, with the same iteration counts, at about 1/3 of the full-double run
time on this GPU (consumer GPUs do double arithmetic several times slower than
float). `-DTOPOPT_DOUBLE=ON` still builds everything in double for comparison.

*(Since then the double CG has been replaced by iterative refinement around a
float32 CG, 3.7: the double operator, at 1/64 of the float rate on a laptop
RTX 3050, had become the largest single cost. The argument above still holds:
the residual that decides convergence is computed in double.)*

---

### 3.6 Semi-coarsening for thin parts

Full coarsening halves all three axes and therefore stops as soon as one axis
becomes odd. For a plate 320 x 320 x 2 voxels that happens after one level
(160 x 160 x 1), leaving a 155 k-dof coarsest problem for the direct solver,
which is refused. When full coarsening stops with more than
`semiCoarsenAbove` (20 000) coarsest dofs, the hierarchy continues by halving
only the axes that still can. Everything else in 3.4 carries over axis by
axis:

- **Elements become boxes** with edges `(a_x, a_y, a_z)` (in fine voxel
  sizes). Their unit-modulus matrix `keBox(a)` is the same 2x2x2 Gauss
  integral as KE0 with the derivative of each shape function divided by the
  edge along its axis and the volume weight `a_x a_y a_z / 8`. Each level gets
  its own matrix in constant memory. A level's `Eh` keeps the meaning
  "mean modulus x h x scale" with scale = the longest edge, and its matrix is
  `keBox(a) / scale`; for cubes this is exactly KE0 with `Eh = E (2h)`, i.e.
  the original rediscretization. The coarse `Eh` is
  `(scale_c / scale_f) / (number of children) x sum of the children's Eh`,
  which is 1/4 for full coarsening as before.
- **Transfers** interpolate trilinearly along halved axes and are the identity
  along the others; the masks are OR-ed over the same stencils.
- **Smoother.** On a box element the diagonal differs between the x, y and z
  components (it is still the same for all eight nodes, by symmetry), so the
  Jacobi scaling carries a per-axis factor, and the eigenvalue bound of 3.3 is
  computed from that level's matrix.
- The coarsest level is factorized with its own box matrix.

Hierarchies that full coarsening already handles (every test case before this
change) are built exactly as before, with the same arithmetic.

### 3.7 Mixed-precision iterative refinement (`GpuSolver::solve`)

**Why.** In 3.5 every CG iteration applied the operator once in double. On a
GPU whose double rate is 1/64 of its float rate (laptop RTX 3050), that one
product cost 9.2 ms on the 3.4 M-dof bar-hook grid against 0.6 ms in float;
with the vector operations, an iteration cost ~21 ms, of which the float
V-cycle was only ~8 ms. Profiling the 19-minute bar-hook run put
`kApplyK<double>` at the top of the GPU time.

**What.** Classical iterative refinement (Wilkinson; Carson & Higham 2018 for
the GMRES/CG variant):

    r = f − K u                         (double)
    solve K d = r approximately         (float32 CG, float32 V-cycle)
    u ← u + d                           (double)
    repeat until ‖f − K u‖ / ‖f‖ ≤ rtol (double)

The inner CG runs to a relative reduction of `max(0.3 rtol / rel, 10⁻⁴)`
(`rel` = the current true relative residual): just enough to finish in this
pass, but never beyond what float32 resolves reliably. 10⁻⁴ was measured
against 10⁻⁶ on the bar-hook bracket: 10⁻⁶ cost 8 % more inner iterations in
total, because each pass then works on digits the next pass has to recompute
anyway. At most 8 passes; `maxIter` counts inner iterations over all passes.
The answer is judged only by the double residual, so it is as accurate as the
double CG of 3.5 (the float32 floor `ε κ` of 3.5 only limits how much one pass
can gain, not the final accuracy). Typical solves take 1–3 passes.

**The cancellation fix in the float operator.** The first version failed
`test_semicoarsen`: on the thin plate (320 x 320 x 2 voxels) the float CG
stopped after one iteration with `pᵀKp = −75` where double gives `+1.24`. The
cause is cancellation: for a smooth field each element's `K_e u_e` is a small
difference of terms of size `|K_e| |u_e|`, and float32 keeps none of its
digits. The fix uses that rigid translations are in every element matrix's
null space, so for node `n`

    (K_e u_e)_n = (K_e (u_e − 1 ⊗ u_n))_n

i.e. each node subtracts its own displacement from its element's nodal values
before multiplying (`kApplyK`). The product is the same; the large common part
is gone before any rounding. This is free (one subtraction per load) and also
helps double: the plate's full-coarsening case went from 64 to 20 iterations
(25 in the refinement build), semi-coarsening from 732 to 231–246, the same
final error (6–9e-11).

**Fused smoothing steps.** Each Chebyshev step (3.3) is a residual product
`r = b − A x` followed by an update of `d` and `x` that reads `r` again. The
two are fused into one kernel (`kApplyKCheb`) that computes `r` per node in
registers and writes the new iterate. Neighbouring threads still read the old
`x`, so the new one goes to a second buffer (the level's residual buffer, idle
during smoothing) and the steps alternate between the two; when the number of
fused steps would be odd, the first step stays unfused so the result ends in
`x`. Same operations in the same order: the 3D bracket gave identical digits
and PCG counts, with 12 % less time per design iteration.

**Effect.** Bar-hook bracket, whole generation: 1136 s → 718 s (mixed
precision and the cancellation fix), per solver iteration ~21 ms → ~11 ms.

## 4. Design parametrisation (`src/gpu/pipeline.cpp`, kernels)

### 4.1 SIMP

    E(x̄) = E_min + x̄ᵖ (E₀ − E_min)

For `p > 1`, intermediate density is stiffness-inefficient: half the material
gives `(½)ᵖ` of the stiffness, so the optimizer is pushed to 0/1. `p = 1` gives
a convex problem (variable-thickness sheet) with a unique optimum; starting
there and raising `p` gradually (continuation) reduces the chance of an early
commitment to a poor local optimum. It does not guarantee the global optimum.

### 4.2 Density filter

Without regularisation the discrete problem has checkerboards and
mesh-dependent solutions (finer mesh → ever finer members). The filter replaces
each density by a weighted average over a ball of radius `r_min`:

    x̃_e = Σ_f w_ef x_f / Σ_f w_ef,     w_ef = max(0, r_min − |c_e − c_f|)

No feature much thinner than `r_min` can appear in `x̃`. The sum runs over
voxels inside the part, so the part boundary does not act as "void".

### 4.3 Heaviside projection

The filter leaves a gray transition band of width ~`2 r_min` around every
member. A smoothed step sharpens it:

    x̄ = ( tanh(βη) + tanh(β(x̃ − η)) ) / ( tanh(βη) + tanh(β(1 − η)) )

`β → 0` is the identity, `β → ∞` a step at `η`. `β` is doubled gradually
because a sharp step makes the problem badly nonlinear (gradients vanish away
from `x̃ = η`). Derivative:

    dx̄/dx̃ = β (1 − tanh²(β(x̃ − η))) / ( tanh(βη) + tanh(β(1 − η)) )

Keep-solid/keep-void voxels: their design value is frozen at 1/0 (neighbours
feel them through the filter) and their physical density is overridden to
exactly 1/0, so the derivative of `x̄` there is zero.

---

## 5. Sensitivities

### 5.1 Compliance with respect to physical density (adjoint argument)

For one load case `c = fᵀu` with `K(x̄) u = f` and `f` independent of the
design. Add zero times an arbitrary multiplier `λ`:

    c = fᵀu − λᵀ(K u − f)
    dc/dx̄_e = (fᵀ − λᵀK) du/dx̄_e − λᵀ (∂K/∂x̄_e) u

The unknown `du/dx̄_e` is eliminated by choosing `Kλ = f`, i.e. `λ = u`:
compliance is self-adjoint and needs no extra solve. Since only element `e`
depends on `x̄_e` and `K_e = E(x̄_e) h KE0`:

    dc/dx̄_e = − (dE/dx̄_e) h · u_eᵀ KE0 u_e = − p x̄_eᵖ⁻¹ (E₀ − E_min) h · u_eᵀ KE0 u_e ≤ 0

Adding material never increases compliance. With several load cases the
objective is `Σ_i w_i c_i` and the sensitivities add with the same weights.
Fixed DOFs need no special treatment: `u = 0` there.

### 5.2 Chain rule through projection and filter

`c` depends on `x` only through `x̃(x)` and `x̄(x̃)`:

    dc/dx_f = Σ_e (dc/dx̄_e) (dx̄_e/dx̃_e) (∂x̃_e/∂x_f),     ∂x̃_e/∂x_f = w_ef / W_e,  W_e = Σ_f w_ef

So: multiply elementwise by the projection derivative, then apply the
*transpose* of the filter: `g_f = Σ_e w_ef (g̃_e / W_e)`. Near the part boundary
`W_e` varies, so the transpose is not the same as filtering again; the code
divides by `W_e` before the convolution. The volume `V = (1/N) Σ x̄_e` goes
through the identical chain starting from `dV/dx̄_e = 1/N`.

The finite-difference test (`tests/test_gradient.cpp`) checks the whole chain
in double precision on the CPU and then the GPU result against that.

---

## 6. Optimizers

### 6.1 Optimality criteria (`Optimizer::updateOC`)

Lagrangian `L = c(x) + Λ (V(x) − v*)`. At an interior optimum
`∂c/∂x_e + Λ ∂V/∂x_e = 0`, i.e.

    B_e := −(∂c/∂x_e) / (Λ ∂V/∂x_e) = 1

`B_e > 1` means material at `e` buys more stiffness than its price `Λ`, so `x_e`
should grow. The heuristic fixed-point update is

    x_e ← clamp( x_e · B_e^½ ,  [x_e − m, x_e + m] ∩ [0, 1] )

with move limit `m` and damping exponent ½. `Λ` is found by bisection so that
the *physical* volume `V(x̄(x̃(x_new)))` equals `v*`; the filter and projection
are re-applied inside the bisection because that map is not volume preserving.
OC handles exactly one constraint with `∂c/∂x ≤ 0`, which is why MMA is needed
for stress constraints.

### 6.2 Method of Moving Asymptotes (`src/core/mma.cpp`)

MMA (Svanberg 1987) replaces objective and constraints at the current point
`x⁰` by convex separable approximations and solves that subproblem exactly.
For a function `g` with gradient `∂g/∂x_j` at `x⁰`:

    g̃(x) = r + Σ_j ( p_j / (U_j − x_j) + q_j / (x_j − L_j) )
    p_j = (U_j − x⁰_j)² · max(∂g/∂x_j, 0)  (+ small regularisation)
    q_j = (x⁰_j − L_j)² · max(−∂g/∂x_j, 0) (+ small regularisation)

`r` is chosen so `g̃(x⁰) = g(x⁰)`; differentiating shows `∂g̃/∂x_j = ∂g/∂x_j` at
`x⁰`. Each term is convex for `L_j < x_j < U_j`. The asymptotes `L_j, U_j`
control curvature: close asymptotes give a conservative, strongly curved
approximation. They are adapted per variable: if `x_j` oscillated over the
last two iterations they move closer (factor 0.7), if it moved monotonically
they move away (factor 1.2). For compliance the reciprocal form is natural:
a bar's compliance is ∝ 1/x.

The subproblem, with artificial variables `y_i ≥ 0`, `z ≥ 0` that keep it
feasible, is

    min  g̃₀(x) + a₀ z + Σ_i ( c_i y_i + ½ d_i y_i² )
    s.t. g̃_i(x) − a_i z − y_i ≤ 0,   α_j ≤ x_j ≤ β_j

(`a₀ = 1, a_i = 0, c_i = 1000, d_i = 1`; `α, β` combine the box, the move limit
and a margin to the asymptotes.) It is convex and separable, and is solved by a
primal-dual interior-point method: write the KKT conditions with complementary
products relaxed to `ε` (e.g. `ξ_j (x_j − α_j) = ε`), apply Newton's method, and
reduce `ε` tenfold until `10⁻⁷`. Because the problem is separable, the Newton
system eliminates all per-variable unknowns in closed form and leaves a dense
`(m+1)×(m+1)` system in the constraint multipliers, so cost is `O(n·m²)` per
Newton step with `m` = number of constraints (1 now, 2 with stress). A line
search halves the step until the residual norm decreases while every variable
stays strictly inside its bounds.

The objective is scaled by its first value and the volume constraint is written
as `V/v* − 1 ≤ 0`, so both are O(1), as the method expects.

**On the GPU** (`src/gpu/mma_gpu.cu`, the default). Everything above except the
`(m+1)×(m+1)` solve is a loop over the variables: forming `p, q, α, β` and the
asymptotes, the KKT residual, the sums that build the Newton system, the step
and its feasibility bound, and the line-search trial point. Each loop is one
kernel; the sums and maxima are reduced per block in a fixed order and finished
on the host, which runs the same control flow as the CPU class (ε loop, Newton
iterations, step halving). Two memory savings: the constraint gradients are
overwritten by `p` in place, and the Newton quantities `δx_j`, `D_j` and `G_ij`
are recomputed in the step kernel instead of stored (the iterate has not
changed in between), so the GPU class holds `15 n + 2 m n` doubles. Only the
order of floating-point sums differs from the CPU version; the iterates agree
to 1e-11 or better (`tests/test_mma_gpu.cpp`). The CPU class stays as the
reference and is selected with `mmaOnGpu = false` / `--mma-cpu`.

### 6.3 Continuation and stopping

`p` goes 1 → 3 in steps of 0.25 every 5 iterations; then `β` goes 1 → 32,
doubling every 25 iterations. Stopping criteria are only evaluated once both
have reached their final values: max density change below tolerance, objective
flat over 5 iterations, or the iteration limit. The schedule is a default, not
a derived quantity; it is exposed in the settings.

The density change is measured on the *physical* density `x̄`. Design variables
in regions that end up void have almost no influence on the structure
(`dx̄/dx̃ → 0` away from the threshold once `β` is large), so they can keep
moving at the move limit long after the structure has stopped changing;
measuring `max|Δx|` there would never signal convergence.

### 6.4 OC versus MMA in practice

Measured on the 60×4×20 cantilever with the default continuation:

- OC: once `β ≥ 8` the update moves variables by the full move limit every
  iteration, the objective jitters by ~1 % and nothing converges within 300
  iterations (final compliance 1760). The OC update is a heuristic fixed-point
  iteration with a fixed damping exponent; the steep projection makes the map
  from `x` to stiffness much more nonlinear than that damping assumes.
- MMA: smooth convergence in 188 iterations, compliance 1680 (4.5 % lower),
  grayness 0.01 %. Its per-variable asymptotes tighten automatically on
  variables that oscillate.

Hence MMA is the default. OC remains for filter-only runs without projection,
where it is fast and where it is validated against the reference algorithm.

### 6.5 The MMA subproblem through its dual (`GpuMMA::dualSubsolver`)

With `a_i = 0` the subproblem of 6.2 decouples per variable once the
multipliers `λ` are fixed, so it can be solved through its dual: for given
`λ`, each `x_j` minimizes its own 1-D function, and the dual
`W(λ) = min_x L(x, λ)` is concave in the `m` multipliers. Newton on `W` needs
one pass over the variables per step (the gradient is the constraint residual,
the Hessian `−Σ_j ∂g_i/∂x_j ∂g_k/∂x_j / ∂²L/∂x_j²`), about 10 passes per
update instead of the interior point's ~1000 (6.2: ~280 Newton steps, each
with several passes).

**The barrier matters.** The first version solved the exact subproblem and
changed the optimization: in topology optimization each design gradient is
~10⁻⁶ (one voxel's share of an O(1) objective), the same size as the interior
point's final barrier terms `ε/(x_j − α_j)` with `ε = 10⁻⁷`. That barrier
holds the variables back from their bounds; on the bar-hook bracket the
design changed by 0.033 per iteration under the interior point and by the
full move limit 0.05 under the exact dual, and the stress constraint then
overshot to 1500 MPa within two iterations. So the dual solves the *barrier*
problem the interior point ends on: per variable the root of

    p/(U−x)² − q/(x−L)² − ε/(x−α) + ε/(β−x) = 0

(increasing in `x`; safeguarded Newton from the previous value), `y_i` from
`c + d y − ε/y = λ`, and slacks `s_i = ε/λ_i`, so

    ∂W/∂λ_i = g̃_i(x(λ)) − y_i − b_i + ε/λ_i

which keeps `λ > 0` without projections. Converged when that residual is
below `10⁻¹¹ (1 + |b_i|)`; otherwise the interior point runs.

**Validation** (`test_mma_gpu` part 5): against the CPU interior point with
each barrier solved to `10⁻⁶ ε` instead of `0.9 ε`, the iterates agree to
5e-11 (toy problem), 1e-8 (150 iterations of the separable problem) and 5e-12
(cantilever step). On the bar-hook bracket it matched the interior point to
~1e-7 per update, except where the interior point's own stopping rule (0.9 ε)
left it further off (2e-2 once).

**Where it is used.** On for minimum compliance, off (interior point) for
minimum volume. The 3D bracket (minimum compliance) gave the same final-part
numbers to 4-5 digits with it (compliance 30.4489 / 11.2850 N mm against
30.4490 / 11.2850, safety factor 6.62, 70.6 g) and the MMA updates went from
31.7 s to 20.0 s of the run. The bar-hook bracket (minimum volume with a stress
limit) came out at 18.47 g and an expected limit of 2.19 x with it, outside the
acceptance band fixed for this work (17.7 g ± 3 %, 2.05 x ± 5 %;
`docs/progress/speed_targets.md`), for a saving of ~40 s of 718 s. That
optimization is sensitive to small per-step differences, and one run cannot
tell whether this one was noise or systematic, so minimum volume keeps the
interior point until a study with several runs settles it.
`TOPOPT_MMA_COMPARE=1` solves every subproblem both ways and prints the
largest difference in x (diagnostic; slow).

---

## 7. From CAD surface to voxels (`src/core/mesh.cpp`, `voxelize.cpp`)

### 7.1 Enclosed volume of a triangle mesh

By the divergence theorem with `F = x/3`, `V = ∮ (x·n)/3 dA`. For a triangle
`(a, b, c)` that integral is the signed volume of the tetrahedron it forms with
the origin, `a·(b×c)/6`. Summed over a closed surface with outward-facing
(counter-clockwise) triangles this gives the enclosed volume; a negative sum
means the surface is inside-out, which the importer uses to flip it. The
normals stored in STL files are ignored; they are frequently wrong.

### 7.2 Inside/outside by signed ray crossings

A point is inside a closed, consistently oriented surface if a ray from it
crosses the surface an odd number of times. Counting *signed* crossings
(+1 where the ray enters, −1 where it leaves, decided by the sign of the
triangle normal along the ray) gives the winding number, which is also right
for overlapping shells: inside the union the count is non-zero, whereas plain
parity would call the overlap "outside".

One ray is shared by a whole column of voxels: for each axis, every triangle is
projected onto the perpendicular plane, the columns whose sample point falls
inside the projected triangle are found with edge functions (barycentric
coordinates), and the crossing coordinate along the axis is interpolated. Each
column's crossings are sorted and the winding number is accumulated while
walking along the column. Cost is proportional to the triangles' projected
area in voxels plus the number of voxels.

### 7.3 Why three directions and a vote

If the surface has a gap, a ray through the gap misses a crossing and
misclassifies part of its column. The same voxels are also tested by rays
along the other two axes, which pass through different triangles, so the
classification uses the majority of the three directions. The number of voxels
where the directions disagreed is reported; zero means the surface behaved as
a closed one. This is not a full generalized winding number: two gaps that
line up along two axes can still fool it, and a large missing patch cannot be
repaired by any voting.

Sample points are the voxel centres shifted by about 10⁻⁵ h, different in each
direction, so that rays do not run exactly along mesh edges or through
vertices of axis-aligned CAD geometry, where a crossing would be counted for
two triangles or for none.

### 7.4 Grid padding

The multigrid hierarchy halves the grid until a dimension becomes odd, so
dimensions are rounded up to a multiple of `2^k` (k ≤ 5, limited by the
thinnest direction, which must keep at least one voxel on the coarsest level).
Padding voxels are "outside": zero stiffness, no unknowns in the solve, but
they do occupy memory. The staircase surface of the voxel model means surface
stresses on curved or inclined faces are mesh-dependent; volume converges with
`h` (measured in `tests/test_voxelize.cpp`).

---

## 8. Stress check (`kElementStress` in `src/gpu/kernels.cu`, `src/gpu/analysis.cpp`)

### 8.1 Stress at the voxel centre

Strain is `ε = B u_e` (section 1.2). At the centroid `ξ = (½,½,½)` every shape
function derivative is `∂N_m/∂x_a = ±1/(4h)`, positive for the four nodes on
the far side in direction `a`, negative for the four on the near side. So, for
example,

    ε_xx = (1/4h) Σ_m s_x(m) u_x(m),      γ_xy = (1/4h) Σ_m [ s_y(m) u_x(m) + s_x(m) u_y(m) ]

with `s = ±1`: the strain is the difference between the average displacement of
opposite faces divided by `h`. The centroid is where the trilinear element's
strain is most accurate (it is the 1-point Gauss point; strains at the corners
are polluted by the parasitic shear discussed in section 1.4).

Stress follows from Hooke's law with the Lamé constants,

    σ = λ tr(ε) I + 2 μ ε,     τ_xy = μ γ_xy, ...

and the von Mises equivalent stress is

    σ_vM = sqrt( ½[(σ_xx−σ_yy)² + (σ_yy−σ_zz)² + (σ_zz−σ_xx)²] + 3(τ_xy² + τ_yz² + τ_zx²) )

which equals the uniaxial stress in a tension test and is compared with the
yield strength: safety factor `= σ_yield / max σ_vM`.

### 8.2 Which modulus

`λ, μ` are those of the *solid* material (`E₀`), not the SIMP-interpolated
ones: a voxel with density 0.6 is, physically, either material or not. For a
near-0/1 design this distinction hardly matters; the stress is evaluated only
for voxels with density ≥ 0.5 and those are treated as fully solid. The
displacements still come from the SIMP model the optimizer used, so for a gray
design the stresses are those of solid material undergoing the gray model's
strains, which over-estimates. The verification step (section 9.4) re-analyses
a strictly 0/1 model and is the cleaner number.

### 8.3 How far to trust it

Measured against beam theory (`tests/test_stress.cpp`): 0.19 % error in both
the bending-dominated outer rows and the shear-dominated rows at the neutral
axis, at 16 voxels through the thickness.

Limits that no refinement of this code removes:

- **Singular points.** At a re-entrant corner, a point load, or the edge of a
  clamped face the exact elastic stress is infinite; the computed peak grows
  without bound as voxels shrink. The reported *maximum* is therefore often a
  single voxel at such a point. The 99.9th percentile is printed next to it as
  a less mesh-dependent indicator; it is not a substitute for judgement.
- **Staircase surfaces.** On inclined or curved boundaries the voxel model has
  steps; surface stresses there oscillate and converge slowly.
- **Voxel-centre values under-read surface peaks**: the highest bending stress
  is at the surface, half a voxel beyond the outermost centre.
- **Material model.** Isotropic, linear elastic, no layer-adhesion weakness, no
  creep, no fatigue. For FDM parts the strength across layers is typically well
  below the in-plane strength; use the weaker value as the yield strength.

---

## 9. Export (`src/core/isosurface.cpp`) and verification

### 9.1 Isosurface by marching tetrahedra

The exported surface is the set where the density field equals 0.5. Samples
are the voxel-centre values; each cube between 8 neighbouring samples is split
into the 6 tetrahedra that share its main diagonal (one per ordering of the
axes: start at corner 0, step along the three axes in that order, end at
corner 7). Inside a tetrahedron the field is taken as linear, so its level set
is a plane: one triangle if 1 or 3 corners are inside, a quadrilateral if 2
are. Surface vertices lie on tetrahedron edges at the linearly interpolated
crossing, and each edge crossing is created once and shared.

Why not classic marching cubes: its 256-case table has ambiguous
configurations (two diagonally opposite corners inside) that can leave holes
unless resolved consistently, and a hand-typed table is an easy place for a
silent error. With tetrahedra there are no ambiguous cases, and because every
cube uses the same subdivision the diagonals on shared faces coincide, so the
surface is a closed manifold by construction. The cost is roughly twice the
triangle count. One layer of zeros around the grid closes the surface at the
grid boundary. Orientation is fixed per triangle so the normal points from
the inside corners to the outside corners.

### 9.2 Which field

The *filtered* density `x̃` on design voxels, 1 on keep-solid voxels, 0 on
keep-void and outside voxels. `x̃` varies smoothly over about `2 r_min`, so the
linear interpolation places the surface accurately; the projected density `x̄`
is almost a step and would give a staircase. Since the projection threshold is
`η = 0.5`, `x̃ = 0.5` and `x̄ = 0.5` are the same surface. Measured on a sphere
(`tests/diag_isosurface.cpp`), surface-area error against the exact sphere:

| density ramp across the surface | area error | radius scatter |
|---|---:|---:|
| binary (0/1) | +27.8 % | 0.141 mm |
| 1 voxel  | +4.7 %  | 0.045 mm |
| 2 voxels | +0.11 % | 0.006 mm |
| 3 voxels | −0.06 % | 0.002 mm |

(h = 0.5 mm, R = 10 mm.) This is one more reason to keep `r_min` at 1.5 voxels
or more. Where the field *is* a step, at the part's own boundary and at the
edge of keep-solid regions, the surface is a chamfered staircase.

### 9.3 Taubin smoothing

Laplacian smoothing moves each vertex toward the average of its neighbours,
`p ← p + λ (mean(neighbours) − p)`. Repeated, it removes noise but also
shrinks the body (a sphere contracts). In terms of surface frequencies `k`
(eigenvalues of the umbrella operator, `0 ≤ k ≤ 2`) one step multiplies a
component by `(1 − λk)`. Taubin's method alternates a shrinking step `λ > 0`
with an inflating step `μ < −λ`; a pair multiplies by

    f(k) = (1 − λk)(1 − μk)

which is ≈ 1 for small `k` (large-scale shape is kept), equals 1 exactly at
`k_PB = 1/λ + 1/μ`, and is < 1 above it (fine noise is removed). With the
defaults `λ = 0.5`, `μ = −0.53`, `k_PB ≈ 0.11`.

It is "volume preserving" only approximately, and it cannot repair a staircase
whose steps are wide compared with the mesh (those are low-frequency shape,
which it preserves by design). Measured: on a binary sphere 20 passes reduce
the radius scatter from 0.141 to 0.089 mm and 100 passes only to 0.070 mm while
the volume drifts by +0.45 %; on a box 20 passes change the volume by +0.13 %,
where plain Laplacian smoothing with the same `λ` loses 3.2 %. Hence a small
default (10 passes): enough to soften the chamfered staircases, too few to
drift.

### 9.4 Verification

The exported mesh is voxelized again on the same grid (section 7), giving a
strictly 0/1 model: solid inside the mesh, `E_min` elsewhere in the part. All
load cases are solved again with the original supports and loads and compared
with the analysis of the optimized field: compliance, maximum and 99.9th
percentile von Mises stress per load case, and mass (enclosed mesh volume
against `Σ ρ h³`).

What it shows: thresholding and smoothing did not disconnect a member or
change the stiffness. What it does not show: it uses the same voxel size, so
it is not a mesh-convergence check, and a surface feature thinner than a voxel
is invisible to it. A real check of the printed part needs an independent FE
analysis on a body-fitted mesh, or a test.

---

## 10. What the validation does and does not establish

- Element and assembly: patch test and comparison with an independent direct
  solve establish that `K u = f` is solved correctly for the *voxel model*.
- Discretisation error: the Timoshenko comparison shows how fast the voxel
  model approaches the continuum answer under refinement for a bending case.
- Sensitivities: finite differences establish that the gradient is the gradient
  of the implemented objective.
- Optimizer: agreement with an independent implementation of the published
  top3d algorithm shows the loop does what that algorithm does. It does not
  show that a result is a global optimum; SIMP problems are non-convex.
- Not covered: staircase boundaries of imported curved geometry, and anything
  about real printed-part behaviour (anisotropy, layer adhesion).

---

## 11. Stress-constrained optimization (`src/gpu/pipeline.cpp`, `optimizer.cpp`, kernels)

The problem solved when the stress constraint is on:

    minimize   Σ w_i f_iᵀu_i                       (weighted compliance, as before)
    subject to V(ρ)/V₀ ≤ v*
               c_i · σ_PN,i(ρ) ≤ σ_lim             for every enabled load case i

### 11.1 Why local stress constraints need relaxing ("singularity")

Requiring `σ_e ≤ σ_lim` in every voxel has a pathology: as a member is thinned
toward nothing, its strain (and so its solid-material stress) stays finite or
grows, so the constraint stays active right up to ρ = 0, yet at ρ = 0 the
voxel is void and should carry no constraint at all. The true optimum sits at
the end of such a degenerate branch, where gradient methods cannot go. The
standard cure is to define the stress of intermediate material so that it
vanishes continuously with density:

    σ_e = ρ_e^q · σ̂_e,      σ̂_e = von Mises of D(E₀) ε_e      (q = 0.5)

`σ̂_e` is the solid-material stress of section 8. With `q < p` (stiffness goes
like ρᵖ, p = 3) gray material is penalised in stress terms too: it carries a
high stress relative to the stiffness it provides.

### 11.2 Aggregation: the p-norm

Millions of local constraints are replaced by one smooth function per load
case,

    σ_PN = ( Σ_e σ_e^P )^(1/P)      (P = 8)

which tends to `max_e σ_e` as `P → ∞` and always over-estimates it:
`max ≤ σ_PN ≤ N^(1/P) max`. A large `P` tracks the maximum better but makes
the function nearly non-smooth (one voxel dominates and the optimizer
oscillates between hot spots); a small `P` is smooth but only loosely related
to the peak. (Numerically the sum is formed as `max · (Σ (σ_e/max)^P)^(1/P)`
so that large exponents cannot overflow.)

### 11.3 Adaptive normalization

Because `σ_PN` over-estimates by a design-dependent factor, constraining it
directly would be far too conservative. Following Le et al. (2010), the
constraint is `c · σ_PN ≤ σ_lim` with

    c_k = α · (max_e σ_e / σ_PN)_k + (1 − α) · c_{k−1}

so that `c σ_PN` equals the true maximum when the design stops changing. `c`
is treated as a constant when differentiating. With a fixed `α` the constraint
function itself changes every iteration; on the L-bracket this produced a
small limit cycle (period 5, 0.05 % in compliance) that never met the stopping
criteria. Once continuation has finished the update is therefore damped,
`α_k = α · 10/(10 + k)`, which makes the constraint stationary and let the same
run converge in 219 iterations.

### 11.4 Sensitivity by the adjoint method

`σ_PN` depends on the physical density directly (through `ρ^q`) and through
the displacements. Write `g(ρ, u(ρ))` with `K(ρ) u = f`. Then

    dg/dρ_e = ∂g/∂ρ_e + (∂g/∂u)ᵀ du/dρ_e,     and from K u = f:   du/dρ_e = −K⁻¹ (∂K/∂ρ_e) u

Computing `du/dρ_e` for every voxel would need a solve per voxel. Instead
solve one *adjoint* system per load case,

    K λ = ∂g/∂u

and use the symmetry of K:

    dg/dρ_e = ∂g/∂ρ_e − λ_eᵀ (∂K_e/∂ρ_e) u_e = ∂g/∂ρ_e − p ρ_e^(p−1)(E₀ − E_min) h · λ_eᵀ KE0 u_e

(Compliance is the special case `∂g/∂u = f`, so `λ = u` and no extra solve.)
The pieces:

    ∂σ_PN/∂σ_e = (σ_e / σ_PN)^(P−1)
    ∂g/∂ρ_e    = (σ_e / σ_PN)^(P−1) · q σ_e / ρ_e
    ∂σ̂/∂σ      = a = (1/σ̂) [ (2σ_xx−σ_yy−σ_zz)/2, …, 3τ_xy, 3τ_yz, 3τ_zx ]
    ∂g/∂u_e    = (σ_e/σ_PN)^(P−1) ρ_e^q · Bᵀ D a

where `B` is the centroid strain matrix of section 8.1. Since the normal part
of `a` has zero trace, `D a = (2μ a_normal, μ a_shear)`. The adjoint load is
assembled by a per-node gather over the 8 surrounding voxels, exactly like the
stiffness operator, and the adjoint system is solved with the same multigrid
PCG (warm-started from the previous iteration's `λ`). Cost: one extra solve
per load case per iteration. The result is then chained through the projection
and the filter transpose as in section 5.2.

The finite-difference test checks this whole chain in double precision
(agreement 3e-7 to 7e-7) and the GPU result against it (1e-7).

### 11.5 What is and is not constrained

- **Keep-solid voxels are excluded.** Loads and supports act there and the
  stress is singular (section 8.3); including them would make any limit
  unattainable. The post-check of section 8 still reports them, so its maximum
  can exceed the limit even when the constraint is satisfied.
- **Attainability.** A limit below the peak stress of the fully solid part
  cannot be met by removing material. The solid part is analysed first and the
  tool says so; MMA then returns the least-violating design it finds.
- **Voxel-centre stresses on a staircase surface** are what is constrained, with
  all the caveats of section 8.3. The constraint shapes the design (it removes
  sharp re-entrant corners); it does not certify the printed part.
- The problem is non-convex and more so than plain compliance; different
  starting points or parameters give different local optima.

---

## 12. Stresses at curved surfaces: the final-part analysis (`src/core/mesh_query.cpp`, `src/gpu/analysis.cpp`)

Sections 8 and 9.4 described a stress check on an all-or-nothing voxel model
and warned that staircase surfaces make peak stresses unreliable. This section
measures how unreliable, and describes what replaced it as the number to act
on. Everything here was driven by measurements against an exact solution.

### 12.1 The reference problem and what the plain voxel model does

A plate with a circular hole under remote tension `S` has the exact (Kirsch)
solution: hoop stress `σ_θθ = S(1 − 2cos 2θ)` on the hole edge, so 3S at the
sides of the hole; on the ligament `σ_xx = S(1 + a²/2r² + 3a⁴/2r⁴)`. A plate 10
diameters wide raises the peak to 3.03 S. The stress falls away from the edge
very steeply: at the edge `dσ_vM/dr ≈ −8.5 S/a`, i.e. the stress drops by
about a third within one eighth of the radius.

Maximum von Mises stress of the all-or-nothing voxel model, 2D plane stress
(`tests/diag_stress_hole.cpp`), hole 8, 16, 32, 64 voxels across:

    −25 %,  −11 %,  +2 %,  +14 %

It does not converge. Each step of the staircase is a small re-entrant corner,
where the elastic stress is singular, so refining the mesh makes the
largest voxel value grow without limit; it passes through the right answer by
accident. In the first voxel layer individual stresses are wrong by up to 45 %
of the peak. Averaging stresses over a few voxels restores convergence but
from far below (−28 % at 16 voxels across), which would overstate the safety
factor. Neither is usable for a stress concentration.

### 12.2 Partial-volume voxels

The defect is in the model, not in the stress formula: a boundary voxel is
either fully stiff or absent. Giving each voxel the stiffness
`E₀ × (fraction of the voxel inside the part)` removes the staircase from the
mechanics: a surface cutting through a row of voxels now changes the stiffness
smoothly along the row. (This is the SIMP interpolation with exponent 1 used as
a geometric device.) The fractions come from classifying 8³ sample points per
voxel with the voxelizer of section 7 (`voxelFill`). With this model the errors
at voxel centres against the exact solution drop to 5–7 % of the peak in the
first layer and 1–3 % beyond it, and the peak converges monotonically.

Sampling matters: with 4³ samples the fractions are quantised to 1/64 and the
peak moves by several percent either way from one resolution to the next. That
noise made an early version of the test look better than the method is.

Only voxels cut by the surface need sampling. A voxel whose centre is farther
than half its diagonal (`√3 h / 2`) from the surface cannot contain any point of
it, so the whole voxel lies on the side of its centre and its fraction is
exactly 0 or 1. `voxelFill` therefore classifies centres, finds the voxels
within `√3 h / 2` of the surface with the closest-point query, and samples only
those, block by block. Rays are still cast along the whole axis (the winding
number at a sample needs every crossing before it), so the result is the same
as sampling every voxel; `tests/test_fill.cpp` checks that it is bit-identical.

### 12.3 Extrapolation to the surface

With an accurate field the remaining error is where it is sampled: the nearest
solid voxel centre lies up to about a voxel inside the surface, and the field
is steep. For each solid voxel within 1.5 voxels of the surface, let `x₀` be
its distance from the surface (in voxels, along the surface normal through the
closest surface point) and take the values `v₀, v₁, v₂` at `x₀, x₀+1, x₀+2`
along that normal (trilinear interpolation between voxel centres). The value
at the surface is the quadratic through the three points evaluated at 0:

    v(0) = ½(x₀+1)(x₀+2) v₀ − x₀(x₀+2) v₁ + ½ x₀(x₀+1) v₂

capped at `2 v₀` so that a singular point cannot be amplified without bound.
Why quadratic: the curvature of the field is large. For the hole
`σ''/σ ≈ 11/a²` at the edge, so a straight line through two points one voxel
apart reads low by roughly `11/a²` (voxel units): 17 % for a hole 16 voxels
across. Measured (`tests/diag_surface_variants.cpp`, plane strain, exact peak
26.93 MPa), error of the surface peak:

| hole diameter in voxels | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|
| partial volume, no extrapolation | −31.5 % | −23.5 % | −18.3 % | −13.4 % | −10.7 % |
| linear extrapolation | −27.1 % | −16.8 % | −11.4 % | −6.4 % | −4.1 % |
| quadratic extrapolation (used) | −28.2 % | −10.7 % | −6.5 % | −2.7 % | −0.4 % |

Two things to take from the table. The error is always an *under*-estimate, so
the safety factor is slightly optimistic: allow for it. And a feature needs
about 12 voxels across its diameter (radius of curvature ≥ 6 voxels) before the
number means much; 8 voxels across is under-resolved whatever is done.

Extrapolating on the all-or-nothing model makes things worse (+14 % to +44 %),
as it should: it amplifies the staircase noise. The two steps only work
together.

### 12.4 True CAD surfaces in the exported part

The exported surface used to be the isosurface of the density field alone, so
an original surface such as a bolt hole came out as a smoothed staircase of the
voxel model: for a hole of radius 8 voxels, radius 8.16 ± 0.21 voxels. The
export field is now the minimum of the density field and a ramp
`clamp(0.5 + d/(2h), 0, 1)` of the signed distance `d` to the original part
surface (`insideRamp`), two voxels wide, which section 9.2 showed is wide
enough for an accurate isosurface. The same hole now comes out at
8.002 ± 0.009 voxels. This is also what makes 12.2 and 12.3 meaningful at
original surfaces: the final-part model is built from this exported surface.

### 12.5 What is reported, and its limits

After every optimization the tool builds the final surface, fills voxels by
volume fraction, re-solves every load case with the original supports and
loads, and reports per load case the surface peak stress, its location, the
safety factor from it, and the same peak with keep-solid voxels left out.

- **Supports and loads.** A rigidly fixed surface or a load applied to nodes is
  a stress singularity of the *model*; the extrapolation exaggerates it. If the
  peak drops sharply when keep-solid voxels are left out, it was sitting on a
  support or load and says more about the idealisation than about the part.
- **Sharp corners** in the geometry are true singularities; no method gives a
  finite, mesh-independent peak there. Fillet them in CAD.
- **Under-resolved features** read low (table above).
- **The optimizer itself still uses the all-or-nothing model** at the part's
  boundary, including in the stress constraint of section 11. The constraint
  shapes the design; the final-part analysis judges it.
- Everything in section 8.3 about the material model still applies.

### 12.6 The safety factor is taken away from supports and loads

A support in this program holds its nodes rigidly, and a load is spread over
a feature's interface nodes. A wall bolt, for example, holds its whole hole
wall fixed. Next to such a boundary the computed stress is a property of the
idealisation (a singularity, or close to one), not of the part: it grows as
the voxels shrink. A real bolt clamps the boss face and bears on the hole,
which is a separate check.

In every part of the 3D-bracket volume study, the "peak stress" and the
safety factor printed from it were set exactly there: on the M4 hole wall,
2.16 mm from the bolt axis (hole radius 2.15 mm).

The final-part check therefore reports two peaks:

- **The peak away from supports and loads:** voxels touching a held node or
  a loaded node, grown by one voxel, are left out
  (`gpu::supportLoadMask`). This sets the safety factor and the warning.
- **The peak including them:** printed next to it, labelled as a modelling
  singularity.

Unlike the older "outside keep-solid" value, the features themselves count,
except right at their held or loaded surfaces. A boss wall away from the bolt
is included, and so is the junction where a strut meets a boss.

Validation (`tests/test_stress_away.cpp`), on a cantilever 60 x 6 x 6 mm
(0.5 mm voxels, clamped, tip line load):

- The peak away from the boundaries matches beam theory at its position
  within 1.5 %.
- With an added single-node load at mid-span, the stress at that node is 2.1x
  beam theory (singular), and the peak away from it still matches beam
  theory within 1.3 %.

A clamped edge turned out to be only a weak singularity at this resolution
(+1.6 %), unlike the bolt-hole hold of the bracket (+22 % in the 12 % part).

### 12.7 Strength that depends on the print orientation (`layerStrength` in `src/gpu/analysis.cpp`)

An FDM print is weaker across its layers than along them: the bond between
layers fails first when it is pulled apart or sheared. So the same part can
pass printed one way and fail printed another (improvements.md #10).

**Material.** Stiffness stays isotropic (the solve is unchanged). Strength
has three values:

| value | meaning | layer-aware PLA in the library |
|---|---|---|
| `yield` | along the layers (von Mises) | 50 MPa |
| `yieldZ` | tensile, pulling layers apart | 25 MPa |
| `shearZ` | shear of the bond between layers | 0, i.e. `yieldZ`/sqrt 3 = 14.4 MPa |

With `yieldZ` = 0 the material is isotropic and nothing below runs.

**Criterion.** The final-part analysis keeps the full stress tensor σ of every
voxel (centroid strain, as the von Mises kernel). For layers normal to the
build direction n:

- normal stress across the layers: σn = n·σ·n;
- shear on the layer plane: τ = |σ·n − σn n|;
- failure index f = max( σvM / yield, sqrt( (max(σn, 0)/yieldZ)² + (τ/shearZ)² ) ).

Pressure across the layers does not open them, hence max(σn, 0). The index is
linear in the load, so the safety factor is 1/f. This is the quadratic
(Tsai-Hill type) interaction commonly used for the interlayer bond. In-layer
strength is taken as isotropic in the layer plane: a ±45° raster is not
modelled.

**Surface value.** The equivalent stress yield · f is extrapolated to the
surface like the von Mises stress (12.3), away from supports and loads
(12.6). The closest-point queries are shared by all directions
(`surfacePeakStressMulti`).

**Directions.** The 26 build directions of the orientation scoring (17.19)
give 13 different layer orientations, since opposite directions share the
layers. All 13 are checked; each scored orientation gets the factor of its
layers.

**Suggestion.** In support order, the suggestion is the first orientation
whose safety factor reaches the required one (the setup's required safety
factor, else the warning limit, default 2). If none does, it is the strongest.
A design made printable without supports for one direction (`overhang_dir`)
is printed that way, and its factor is reported.

**Which number is acted on.** With a layer-aware material, the final part's
safety factor (warning, JSON `final_part.min_safety_factor`, and the volume
search of 13.1) is the one in the suggested orientation. The table's von
Mises value is still shown, as "along the layers only".

**Validation** (`tests/test_layer_strength.cpp`, tolerances set before
running). A 60 x 10 x 10 mm bar on rollers, with an exactly uniform 10 MPa
traction:

- All nine analytic equivalent stresses (pull and push, layers normal to X,
  Z, X+Z, X+Y+Z, Y+Z) are within 3e-5, the limit being 5e-3. Examples: pull
  across the layers 20 MPa; bond shear under 45° compression 17.32 MPa.
  The governing mode is right in each.
- The tensor reproduces the GPU's von Mises within 1.5e-7.
- With the layer strengths set very high, every direction gives the
  isotropic peak (3e-8), also in bending.

**Wall bracket** (15 %, 3 mm minimum), re-checked with
`topopt_cli check ... --material "PLA (FDM, layer-aware)"`:

| orientation | support needed | safety factor | limited by |
|---|---:|---:|---|
| +X (lying on its wall plate), suggested | 1.8 % | 3.63 | layers pulled apart |
| −Y (on its side), strongest | 33 % | 7.04 | — |
| along the layers only | | 7.77 | |

The old "PLA (FDM, across layers)" entry (25 MPa in every direction) gives
3.89. It is not on the safe side for every orientation: the interlayer
criterion also counts tension that von Mises ignores (e.g. near-hydrostatic
tension).

---

## 13. Minimum volume: the lightest part that is strong enough (`src/gpu/optimizer.cpp`)

What a designer usually wants is not the stiffest part at a volume chosen in
advance, but the least material that meets the requirements:

    minimize   V(ρ)/V₀
    subject to c_i · σ_PN,i(ρ) ≤ σ_lim            (stress, section 11; optional)
               f_iᵀu_i(ρ) ≤ C_max                (compliance per load case; optional)

At least one kind of constraint must be present: without one the optimum is an
empty design. Everything needed already exists: the volume and its gradient
(the objective now), the stress p-norms with their adjoint gradients, and the
compliance of each load case. The only new quantity is the compliance gradient
*per load case*; the compliance formulation only needed the weighted sum. It is
the same formula applied to one case (self-adjoint, section 5):
`∂C_i/∂ρ_e = −E′(ρ_e) u_eᵀ k₀ u_e`, chained through projection and filter.

**Why compliance limits matter.** Compliance `fᵀu` is the work done by the
loads. For a single point force `F` it is `F·δ` with `δ` the deflection along
the force, so a compliance limit is a stiffness requirement in disguise
("the tip may deflect at most δ_max" means `C_max = F δ_max`).

**Duality check.** Minimizing volume subject to `C ≤ C₀`, where `C₀` is the
compliance of the minimum-compliance design at volume `v*`, should give back
volume `v*` (the two problems have the same KKT points). `test_min_volume`
uses this as a validation of the whole formulation.

**Start and scaling.** The design starts at density 1 everywhere (the stiffest
and least stressed design the space allows), so it begins feasible whenever
the limits can be met at all; volume-minimization drifts towards "no
structure" if it starts infeasible or a constraint goes inactive. The
objective is the volume fraction, already O(1); compliance constraints are
written as `C_i/C_max − 1 ≤ 0`, stress constraints as in section 11. The
damped adaptive normalization of 11.3 is used unchanged. The objective-plateau
stopping test watches the volume instead of the compliance.

---

### 13.1 A required safety factor for generated parts

Setting: `safety_factor` S (app: "required safety factor"). The final part's
safety factor is the yield strength over the peak stress away from supports
and loads (section 12.6). Two ways to reach S:

**Stiffness goal: search the volume fraction (recommended).** Each run is an
ordinary stiffness run at a trial volume fraction, with the fast defaults,
judged by its final part. The next trial comes from `nextSearchVolume`
(`generate.cpp`):

1. Until the target is bracketed, the safety factor is extrapolated as
   volume^0.6 (the 3D bracket's trend from 4 to 12 %), aiming 3 % above S.
2. After that, log-log interpolation between the heaviest failing and the
   lightest passing trial.
3. The search stops when a trial passes (>= 0.98 S) within 8 % above S, or
   when the bracket is narrower than 5 %. The lightest passing trial is the
   result.

Tests and results:

- `tests/test_volume_search.cpp` on synthetic curves: a power law and a line
  each take 3 runs, ending 9 % and 13 % above the exact volume; an
  unreachable target stops after 5 runs.
- 3D bracket, S = 2: 12 % -> SF 6.76, 4 % -> 3.60, 1.58 % -> 1.49,
  2.16 % -> 2.39, 1.92 % -> 2.00. Five runs, 11.4 g. Below 2 % the safety
  factor falls faster than the power law, as members approach the 2 mm
  minimum.

**Minimum volume with a stress limit yield / S.** If the final part misses S
by more than 2 %, the run is repeated with the limit scaled by the measured
ratio, starting from the design found (at most twice).

- On the 3D bracket it reached SF 1.98 with 11.9 g, but in about 45 minutes
  of compute, against ~40 for the five search runs.
- It ended in a worse local optimum than the stiffness design: the 2 %
  stiffness part weighs the same and has SF 2.36.

Three fixes were needed to make minimum volume work with the 2 mm rule and
coarse-to-fine:

- the thickness constraint only from beta = 8 (on a grey design it agrees
  with minimum volume to delete material and overrides the stress limit);
- the hand-over to the fine grid at beta = 4, not 8;
- no floating-material removal in the coarse stage.

The volume-creep stop: < 1 % over 20 iterations.

## 14. Partial-volume voxels in the optimizer (`Problem::fill`, kernels, `chain_ref.cpp`)

Section 12 removed the voxel staircase from the *final* analysis. The same
model can be used by the optimizer itself, so that the stress constraint and
the compliance see the part's true boundary instead of a staircase. Each voxel
carries the fraction `f_e ∈ (0, 1]` of it that lies inside the part (section
12.2), and

    E_e   = f_e · ( E_min + ρ_eᵖ (E₀ − E_min) )
    V     = Σ_e f_e ρ_e / Σ_e f_e
    ∂E_e/∂ρ_e = f_e · p ρ_eᵖ⁻¹ (E₀ − E_min),     ∂V/∂ρ_e = f_e / Σ f

i.e. `f` is a fixed geometric factor in front of the SIMP interpolation. The
design variable keeps its meaning ("how much of the material that could be
here is here"); the filter, projection and their chain rules are unchanged.
Voxels that are partly inside but whose centre is outside join the design
space (with their small `f`), so the model's volume is the true part volume.

**Stress constraint.** The relaxed stress `σ_e = ρ_e^q σ̂_e` is evaluated at
the voxel centre with solid-material constants, as before. A voxel that is
mostly outside the part has its centre outside the material; its strain is an
interpolation across the surface, not the material's strain. Such voxels
(`f < 0.5`) are left out of the p-norm. The adjoint load and the sensitivity
are those of section 11 with `∂E_e/∂ρ_e` above (the explicit term does not
involve `f`).

**Supports, loads, keep regions** stay attached to the voxel-centre
classification (their nodes are those of the centre-inside voxels' boundary
faces). With partial voxels around them those nodes are just inside the true
surface; the difference is a fraction of a voxel.

With `f = 1` everywhere every formula reduces exactly to the earlier one; with
no fill field the code path is the earlier one. `test_partial_volume` checks
the gradients against finite differences with a random fill field, the
equivalence for `f = 1`, and what the optimizer's own stress measure does at a
hole.

---

## 15. Supports that leave the part free to move (`src/core/supports.cpp`)

The stiffness matrix of an unsupported body has six zero eigenvalues, one per
rigid-body motion (three translations, three rotations). Supports remove them
only if no combination of rigid motions keeps every fixed degree of freedom at
zero. For a rigid motion `u(x) = t + ω × (x − c)` the value at a fixed dof
(node `x`, axis `a`) is `r(x, a) · v` with `v = (t, ω)` and

    r(x, a) = ( e_a , (e₀ × (x − c))_a , (e₁ × (x − c))_a , (e₂ × (x − c))_a ).

The supports hold the body exactly when `M = Σ r rᵀ` over all fixed dofs (a
6×6 matrix) is non-singular; the eigenvectors of its zero eigenvalues are the
free motions. The rotation columns are divided by the body's half-diagonal so
all six columns are O(1), and an eigenvalue counts as zero below
`max(1e-9, 1e-12 trace M)`. The free subspace is split into pure translations
(rotation part zero) and the rest, which are rotations about an axis along `ω`
through `p = c + (ω × t)/|ω|²` (screw motions report the same axis).

This is done separately for each face-connected piece of the part (voxels that
touch only along an edge or at a corner are hinged, not joined): a piece with
no support at all reports all six motions. The check runs when a problem is
built from a setup (warnings in the app and CLI) and before every CLI run.

---

## 16. Storing only the part on the GPU (`Dims` maps, `solver.cpp`, `pipeline.cpp`)

Voxels outside the part have no stiffness, and nodes that touch no part voxel
carry no unknown: in the operator of section 3 they are rows `y = x` with a
zero right-hand side, so they stay exactly zero through every CG and V-cycle
operation. Storing them costs memory and kernel time in proportion to the
bounding box instead of the part.

Each multigrid level therefore keeps the logical structured grid (and all of
its index arithmetic) but stores node and voxel arrays only for

- voxels of the part: on the fine level `class ≠ Outside`; on a coarse level
  every voxel with at least one stored child (exactly the voxels whose
  rediscretized modulus `¼ Σ E_child` is non-zero);
- nodes touching a stored voxel.

Two `int32` maps per level translate between the two numberings: grid index →
stored index (−1 if absent) and stored index → grid index. Stored arrays are in
grid order, so neighbouring entries stay neighbours in memory. Every stencil
kernel runs one thread per stored entry, recovers its `(i, j, k)` from the
stored → grid map, and looks its neighbours up through the grid → stored map;
an absent neighbour contributes exactly what it contributed before (zero
stiffness, zero residual, zero correction). Pointwise kernels (BLAS, projection,
SIMP, OC, MMA gathers) work unchanged on the shorter arrays. When every voxel of
a level is stored the maps are omitted and the kernels index the grid directly.

What stays grid-sized: the user's Dirichlet masks (one byte per grid node,
because the coarse masks are OR-ed over grid neighbourhoods exactly as before),
the maps themselves (eight bytes per grid voxel), and the coarsest level's
direct solve, which is assembled on its whole (small) grid with the absent
nodes fixed. Host-side fields (densities, stresses, displacements returned by
`Pipeline`) remain grid-ordered; the conversion happens at the upload/download
boundary.

Outside voxels are not the same as keep-void design voxels: the latter keep
`E_min`, stay stored and stay in the system. The arithmetic is the same as
before; only the order of the floating-point sums in the dot products changes
(the partial sums run over different index ranges), which is the size of
difference documented for the GPU MMA (section 6.2).

---

## 17. Generating a part from features (`src/core/generate.cpp`)

Phase 1 of `docs/GENERATE_PLAN.md`. Instead of an imported part, the design
space is built from parametric features the part must contain and the space
around them.

**Shapes as signed distance functions.** Every feature (hole mount, bolt
pattern, pad, tube, block) and every keep-out (box, cylinder, sphere) is an
exact signed distance function `d(x)` (negative inside) in its own frame
(position, axis, rotation about the axis). A feature has a *body* (the boss
ring, pad, tube wall, block) and a *void* (its hole; with "keep clear" the hole
continues along its axis through the whole envelope so the bolt fits, and a
pad keeps the space in front of its face empty). The envelope is the bounding
box of the feature bodies enlarged by a margin per side.

**Voxel model.** At each voxel centre, in order of priority: inside any void
or keep-out → no material (`Outside`); inside a feature body → `Solid`
(keep-solid, with the feature recorded); inside the envelope → `Design`;
otherwise `Outside`. The grid is sized like an imported part's
(`voxelGridForBox`), so the solver's multigrid and sparse storage apply
unchanged.

**Where loads act.** Each feature has an *interface*: for holes the nodes on
the voxel faces between the boss and its hole (the hole wall), for pads the
nodes on the front face, for tubes and blocks every node of the body. A
support fixes the chosen directions there; a force is spread uniformly over
those nodes, so the resultant is exact. Because loads refer to features, not
to mesh faces, editing a dimension keeps them.

**The exported surface.** With `ρ̃` the filtered density (interpolated
trilinearly between voxel centres), `s(x)` the union of feature bodies and
`v(x)` the union of voids, keep-outs and the outside of the envelope, the
exported field is

    φ(x) = min( max( ρ̃(x), ramp(−s) ), ramp(v) ),    ramp(d) = clamp(0.5 + d/(2h'), 0, 1)

on a grid `upsample` (default 2) times finer than the voxels (`h' = h/2`), and
the part is its 0.5 isosurface. Feature surfaces and holes therefore come from
the exact shapes (a hole of radius 4 mm exports at 3.9994 ± 0.0018 mm), while
the generated members follow the density. Taubin smoothing then removes the
voxel facets of the members; vertices whose position the exact shapes decide
are held, the passes are counted at voxel scale (applied `upsample²` times on
the finer mesh, since a diffusion length grows like √passes × edge length),
and any vertex that smoothing pushed into a feature's material or a hole is
projected back onto that surface along the gradient of the material's
distance function `max(s, −v)`.

What the smoothing can and cannot do was measured (`test_generate`, part 4):
on what the optimizer actually exports (filtered density), double resolution
plus smoothing reduces the facet error of a 3 mm rod at 1 mm voxels from 4.9°
to 3.6° (normals vs the true surface) without shrinking it. It cannot turn a
member that the voxel model resolves as a polygon into a cylinder; finer
voxels and a larger filter radius (thicker, rounder members) do that.

### 17.6 Torques and masses under g-loads (phase 2)

**Distributing a force and moment over an interface.** A load on a feature is
a resultant force `F` and moment `M` about a point `p`. With the interface
nodes `x_n` (n = 1..N), their centroid `c` and `r_n = x_n − c`, the nodal
forces are the smallest ones (least `Σ|f_n|²`) with exactly that resultant:

    f_n = F/N + b × r_n,    J b = M + (p − c) × F,    J = Σ (|r_n|² I − r_n r_nᵀ)

(Lagrange conditions of the constrained least-squares problem; `Σ r_n = 0`
decouples force and moment). `J` is the polar "inertia" of the node set; it is
singular only if the nodes are collinear, which is refused with a message.
This is a distributing coupling (as RBE3 in commercial codes): it imposes the
resultant without stiffening the feature.

- **Force:** `p = c`, `M = 0`, so `f_n = F/N` (uniform, as in phase 1).
- **Torque:** `F = 0`: a pure couple, tangential forces growing with the
  distance from the centroid; the moment is the same about any point.
- **Mass `m` with g-load `n` (in g) in a load case:** `F = m g₀ n`
  (g₀ = 9.80665 m/s²) acting at the mass's centre `p` = feature centre +
  offset, so an offset mass also twists the feature. Masses belong to the part
  (all load cases); each load case has its own g-load (default (0, 0, −1):
  resting under gravity; e.g. (0, 0, −5) for a hard landing). The g-load is
  the apparent gravity: acceleration of the part `a` gives `n = g − a` in g.
  Only translation is modelled; angular acceleration and the part's own
  weight are not (phase 3 handles free bodies; self-weight is a later step).

Validation (`tests/test_generate_loads.cpp`): resultant force and moment
exact to ~1e-13 relative for random point sets, a torque on a hole and an
offset mass under two g-loads; an end torque on a 10 × 10 × 80 mm voxel beam
(12 voxels across) gives a bending rotation 0.37 % below `M L / (E I)` and a
twist 0.60 % below Saint-Venant's `T L / (G β a⁴)` (β = 0.140577), both
measured between sections 20 and 60 mm from the clamp.

### 17.7 Free bodies: inertia relief and a 3-2-1 hold (phase 3)

A load case without any support (a frame in flight) has no reactions: the
applied loads accelerate the part. With the lumped masses `m_k` at `p_k`
(total `M`, centre `C`, point-mass inertia `I = Σ m_k (|r_k|² I − r_k r_kᵀ)`,
`r_k = p_k − C`) and the resultant `F`, `M_C` of all applied nodal loads
(forces, torques, the masses' g-loads), the quasi-static rigid-body
acceleration is

    a = F / M,      I α = M_C        (angular velocity terms neglected)

and each mass receives the inertial load `−m_k (a + α × r_k)` at `p_k`,
distributed over its feature's interface as in 17.6. The loads are then
balanced exactly (checked to 1e-9). If `I` is singular (one mass, or masses on
one line) the moment about that line must already vanish, otherwise the case
is refused with a message; a free case without masses is accepted only if its
loads balance by themselves (a squeeze).

The stiffness matrix of a free body is singular (six rigid-body modes). They
are removed by a statically determinate 3-2-1 hold: node A (all three
directions), node B (two), node C (one), chosen far apart among the features'
interface nodes (always solid material), with the directions picked so the
6 × 6 rigid-motion constraint matrix is best conditioned. A determinate hold
under balanced loads carries no reaction (equilibrium alone fixes the
reactions, and the loads have zero resultant), so the deformation is exactly
that of the free body; only the rigid motion is pinned. Being far apart, the
three points stay distinct on the coarse multigrid levels, which keeps the
coarse problems regular.

Displacements of a free case are reported relative to a **reference
feature** (default: the one carrying the most mass, e.g. the flight stack):
the least-squares rigid motion of its interface nodes (`t` = mean
displacement, `J ω = Σ r × u`) is subtracted before the displacement
magnitudes are computed. Stresses are unaffected (a small rigid motion has no
strain), and so is compliance (balanced loads do no work on a rigid motion).
The part's own weight and inertia are not included yet, nor the rotational
inertia of each mass about its own centre (point masses).

Validation (`tests/test_generate_free.cpp`): accelerations of an asymmetric
free beam vs the hand values to 1e-14; loads balanced to 1e-14; the hold is 6
DOFs with a regular constraint matrix; a free-free beam deflects 0.57 % less
than the equivalent simply supported Timoshenko beam; its compliance equals
twice that of the half model with a symmetry plane to 4e-11; relative
deflections and compliance are unchanged (3e-8) when the hold is moved; an
optimized free symmetric part comes out mirror-symmetric (mean |Δρ| 0.0005).

### 17.8 Export and voxel model agree at the envelope (found in phase 3)

The envelope is rounded out to an even number of voxels per axis, so its faces
lie on voxel faces (the grid is centred on it). Before, the outermost voxel
layer could straddle the envelope face: the voxel model counted it whole and
the export clipped it. In the export, the density beyond the envelope is
continued from the nearest voxel inside, so the envelope face (exact) ends the
material that fills the outermost voxels, and the export's sampling grid
extends one voxel beyond the model grid (an envelope that filled the grid
exactly lay on the sampling grid's edge, where the isosurface closed off
~1/12 voxel inside). Effect on the samples: quad frame export volume −39 % →
−2 % vs the optimized field, compliance +113 % → −0.9 %; motor arm −10.5 % →
+0.8 %; wall bracket safety factor 3.07 → 3.24.

### 17.9 Deflection limits and gram budgets (phase 4)

A deflection limit bounds the mean displacement `ū` of a feature's interface
nodes in one load case. For a free body (17.7) it is measured relative to
the reference feature: `ū_rel = ū − (t + ω × d)`, the best-fit rigid motion
of the reference nodes evaluated at the feature's centroid (`d` = centroid
minus the reference centroid). Both are linear in `u`: `ū_a = L_aᵀ u` with
sparse `L_a` (the relative form puts `−I/N_ref + [d]× J⁻¹ [r_n]×` on each
reference node). The measure is `q = |ū|` (any direction) or `|e · ū|`
(along `e`; the sign does not matter), and the constraint is

    g = q / q_max − 1 ≤ 0,     dq/du = Σ_a c_a L_a,   c = ū/q  or  sign(e·ū) e

Its gradient takes one adjoint solve `K λ = dq/du` per limit (warm-started),
then `dq/dρ_e = −dE/dρ · λ_eᵀ k₀ u_e`, chained through projection and filter
exactly as compliance. Deflection limits are ordinary MMA constraints in both
formulations: with "lightest part within limits" they can be the only limit.
The relative functional is rigid-motion invariant, so a free body's 3-2-1
hold does not affect it.

A **gram budget** for "stiffest part" is converted to the volume fraction of
the envelope with the material density: `volfrac = m_budget / ρ / V_env`.

A trap, found while validating: with deflection limits as the only limits,
minimum volume removes everything no limit needs, including the load path of a
loaded feature whose movement is not limited (it then floats on void
stiffness, compliance explodes). The checker therefore requires a limit on
every loaded feature in that setup, or the stress constraint (which keeps
every load carried).

Validation (`tests/test_deflection.cpp`): CPU-double adjoint gradients vs
central finite differences (step-size study, 20 voxels, three limit types
including a free-body relative one) best 2e-8 .. 3e-7; GPU vs CPU 1e-7; the
relative measure is unchanged by a rigid motion (6e-14); minimum volume with a
deflection limit at the load point equals minimum volume with the equivalent
compliance limit (`C = F q`, identical to 5e-10) and ends at the limit
(5e-6); minimum compliance at that volume reaches F x limit within 0.65 %
(duality); a free part with limits on both motors ends at the limit with less
material.

### 17.10 Shape rules: symmetry and flat plate (phase 5)

Mirror symmetry (planes normal to X, Y, Z), N-fold rotational symmetry about
an axis, and a flat plate (2.5D: one outline extruded through the envelope's
thickness) are all the same mechanism: Design voxels are partitioned into
groups that must share one density. The groups are the connected components
(union-find) of "is an image of": a voxel and its mirror image, its rotated
image (nearest voxel centre), and, for a flat plate, every Design voxel of its
column (also across a feature's boss that interrupts the column). The centre of
symmetry is the envelope's centre, which lies on voxel faces (17.8), so mirror
images and 90/180-degree rotations are exact; other angles use the nearest
voxel (reported as approximate).

The design is kept in the subspace of grouped designs: the optimizer averages
the objective and every constraint gradient over each group before the MMA
(or OC) update, and averages the design variables after it (removing round-off
drift). This is the projected gradient: for a group variable `z_g` (all its
voxels equal), `∂f/∂z_g = Σ_{e∈g} ∂f/∂x_e = |g| · mean`, and MMA on the full
variables with averaged gradients takes the same step as on the reduced
problem. The density filter and projection follow (symmetric for a symmetric
envelope); the export averages the filtered field over the groups too, so the
exported part is exactly symmetric / an exact extrusion. The checker warns
when the features themselves do not follow a rule (they stay as placed) and
when an even-fold rotation is asked of a non-square envelope.

Validation (`tests/test_shape_rules.cpp`): every voxel shares its group with
its images (mirror X, X+Y, 4-fold, flat; 0 of 40k-90k pairs missed; groups no
larger than the rule allows); FD of a group variable equals the sum of
element gradients (1e-8); the symmetric two-motor part with a mirror rule is
exactly symmetric (0 difference) at a compliance 0.07 % from the unconstrained
design; the flat-plate design is exactly column-constant and its export an
extrusion (layer difference 0.0002).

### 17.11 Printable without supports: the overhang filter (phase 6)

Langelaar's additive-manufacturing filter (2016 2D, 2017 3D) maps the
blueprint density `x` (after the density filter and projection) to the
printed density `ξ`, layer by layer from the build plate:

    base layer:  ξ = x
    above:       ξ_i = smin(x_i, Ξ_i),   Ξ_i = smax(ξ_s : s ∈ S_i)
    smax(v) = (Σ v^P)^(1/Q),  Q = P + ln N / ln ξ₀   (P = 40, ξ₀ = 0.5, N = 5)
    smin(x, X) = ½ (x + X − √((x − X)² + ε) + √ε)     (ε = 1e-4)

`S_i` is the voxel directly below and its four face neighbours, so material
must rest on material at most 45 degrees out of line. Keep-solid voxels print
(ξ = 1) and support what is above them; voxels outside the part are empty.
The lowest layer of the envelope along the build direction is the build
plate. Stiffness, stress, deflections and volume use `ξ`; the gradient goes
back through the exact adjoint (top layer first: `λ_s += λ_i ∂ξ_i/∂Ξ_i
∂Ξ_i/∂ξ_s`, then `∂f/∂x_i = λ_i ∂ξ_i/∂x_i`). The filter runs on the host (one
pass forward, one per gradient); the export is clipped where the filter
removed blueprint material.

Validation (`tests/test_manufacturing.cpp`): adjoint vs FD for all six build
directions (worst 2e-7); full-chain gradient through the filter vs FD (1e-7)
and GPU vs CPU (8e-7); a dense design prints fully, a floating block does
not; the example bracket printed along +Z / -Z has 1.8 % / 2.2 % unsupported
solid voxels without the filter and 0.00 % with it, at +3.5 % / +1.5 %
compliance.

### 17.12 Erosion-robust design (phase 6, experimental)

The robust formulation (Wang, Lazarov & Sigmund 2011): the filtered field is
projected three times, eroded (η = 0.75), nominal (0.5) and dilated (0.25).
Stiffness, stress and deflections are evaluated on the eroded design, the
volume on the dilated one with its limit adapted every 20 iterations so that
the nominal design meets the volume fraction; the exported part is the
nominal design. In 1D (plates) the eroded design survives only in members at
least one filter radius wide, which is the size guarantee the method is known
for.

Status: the implementation matches an independent reference (eroded,
dilated and nominal values and gradients to ~1e-7), but the size guarantee
was **not** confirmed: on the example bracket the share of material thinner
than 3 mm (morphological opening) was 6.1 % without and 5.5 % with the rule at
15 % volume, and 13.7 % / 12.4 % at 8 %; about 90 % of it lies within two
voxels of a feature, hole or the envelope, where the filter is renormalised
and the method gives no guarantee, and in the interior both designs are
already ~3 mm wide (filter radius 3 mm). The option is therefore offered as
"erosion-robust design (experimental)" without a size claim.

### 17.13 Templates (phase 7)

`quadFrameTemplate` builds a multirotor frame from a few numbers: motors on
the wheelbase circle (X layout), bolt patterns turned with their arms, a
flight stack in the centre, motor-shaft clearances and prop discs as
keep-outs, a flat plate as thick as the bosses with N-fold (and for four
motors mirror) symmetry, masses for motors, stack and battery, and three load
cases: "Punch-out" (full thrust, alternating motor torques; free body),
"Hard landing" (the landing g-load on the masses; standing on the motor
pods, the first one holding all directions) and "Arm strike" (a side hit
across the first arm; free body). `bracketTemplate` joins a bolted pattern
to a loaded one. Both are ordinary setups, editable afterwards.

### 17.14 Wall thickness of an exported part

From the centroid of every triangle a ray is cast inward along the normal; the
distance to the first wall it hits is the wall thickness there (a bounding-
volume hierarchy makes this ~1 s per million triangles). This is how slicers
check walls: unlike voxel measures it is not fooled by sharp edges (a ray
next to an edge still crosses the whole member) and it sees sub-voxel slivers.
Triangles whose ray runs through a feature's own body (a boss wall) are set
apart, since features are kept as placed. Validated on a box (exact), a tube
(1.5 mm wall within 7.5e-5), a 0.3 mm slab and a smoothed export
(`tests/test_wall_thickness.cpp`). `topopt_cli thickness part.stl --min 2
[--setup file]`; the CLI and the app report it after every generate run.

### 17.15 Floating material

Material is split into face-connected pieces (voxels that touch only along an
edge or corner are separate: that does not print, although the finite-element
model joins them through shared nodes). In the final continuation stage the
Design voxels of every piece holding no feature are set to density 0 after
each update, right after the new physical density is computed and before the
next solve (a flood fill, 1-3 % of an iteration). Features are never removed;
a detached feature is reported. The export drops sub-voxel pieces not
attached to the part. Before: the 2.5D quad had 16 floating voxel columns and
4 export slivers, quad_250 28 slivers; after: one piece
(`tests/test_connectivity.cpp`). The floating columns were 45-degree chains
of voxels one voxel wide, which the finite-element model treats as load paths
(shared nodes): removing them raised the voxel-model compliance 4.5 % but
lowered the exported part's by 0.65 %.

### 17.16 Filter padding at the envelope (minimum-thickness rule)

The density filter normally divides by the weights of in-part neighbours, so
next to the envelope's faces it renormalises and a thin skin along a face is
as "full" as a thick member inside (90 % of the thin material in phase 6 lay
there). With the minimum-thickness rule the normalisation is the full kernel
weight, so space outside the envelope (and holes, keep-outs) counts as empty;
across a flat plate's faces it stays renormalised so the plate keeps its
thickness. The normalisation belongs to one filter radius (`filterNormR`): an
analysis without a filter must not use it (`tests/test_filter_pad.cpp`).

### 17.17 Minimum member thickness: geometric length-scale constraint

Zhou, Lazarov, Wang & Sigmund (2015): with the filtered density ρ̃, its
projection ρ̄ and the eroded threshold η_e = 0.75,

    g = (1/n) Σ_design ρ̄_e exp(−c |∇ρ̃_e|²) min(ρ̃_e − η_e, 0)²  ≤  ε

with c = R⁴ (R the filter radius in voxels), ∇ by central differences (outside
the part counts as empty, except across a flat plate's faces) and ε = 1e-6.
The indicator picks the members' centre lines (zero gradient, solid); there
the filtered density must reach 0.75, which a member narrower than about the
filter radius cannot do (exact in 1D with the cone filter; round struts come
out wider). The filter radius is set to the minimum thickness and the voxel
size to at most a third of it. One extra constraint, no extra solve; active
once the projection has started. Gradient exact to 6e-9 vs finite differences,
GPU vs CPU 1e-7 (`tests/test_min_thickness.cpp`). On the wall bracket with a
2 mm minimum: 0.000 % of the generated surface thinner than 1.67 mm (2 mm
minus one export step; 5.2 % without the rule, 2.1 % with the experimental
robust option), final-part compliance 29.0 vs 29.3 N mm without the rule.

### 17.18 Volume continuation for low volume fractions

The usual start is a uniform design that meets the volume limit. At 2 % that
is a density of ~0.015 everywhere: so thin that a single MMA step (move limit
0.2, or even 0.05) removes whole load paths. Measured on the 3D bracket
(0.67 mm voxels): compliance x600 within 4 iterations, after which the
objective, scaled by its first value, dominated MMA's subproblem and the
volume jumped to 0.18. For generated parts the volume limit therefore starts
at `volStart` = 12 % (a fraction that ran smoothly) and falls geometrically
to the target during the SIMP continuation (40 iterations: p 1 -> 3), so
members thin out instead of vanishing:

    V_lim(it) = V_start (V / V_start)^t,   t = min(1, (it - 1) / 40)

Off when the target is at least `volStart`, for minimum volume and for the
robust option. `tests/test_volume_continuation.cpp`; on the 3D bracket at 2 %
the volume follows the limit within ~4 % and ends at 0.0200.

### 17.19 Build orientation

A slicer adds support under every surface that faces down by more than the
overhang angle (45 degrees) and does not rest on the plate. For a build
direction d (up) a triangle with outward normal n needs support when
n.d < -cos 45 deg and it is higher than 0.5 mm above the lowest point along d;
the flat contact with the plate is the down-facing area within that 0.5 mm.
The 26 directions of a cube's faces, edges and corners are scored and sorted
by overhang area (in steps of 1 % of the surface), then by plate contact;
directions with less than 20 mm^2 of plate contact come last.
`src/core/orientation.cpp`, `tests/test_orientation.cpp` (box: exact;
mushroom from voxels: cap underside 230 vs 240 mm^2 built stem down, none cap
down).

### 17.20 Starting designs from earlier results: warm start, coarse-to-fine

A design-variable field is resampled by position onto another voxel grid:
trilinear interpolation between voxel centres, where voxels outside the part
(stored as -1) are skipped and the weights renormalised over the rest, so the
density next to the envelope is not thinned. Exact on the same grid; linear
fields are reproduced to 5e-8 on a finer, shifted grid
(`tests/test_warm_start.cpp`). Every run writes its design variables
(`design.bin`, density file version 2, which also stores the grid origin).

- **Warm start** (`generate --warm-start design.bin [--warm-beta 4]`): the run
  starts from the earlier design at the end of the penalty ramp (p = 3) and at
  the given projection step, without volume continuation.
- **Coarse-to-fine** (`generate --coarse-to-fine [--c2f-beta 8]`): the penalty
  ramp and the projection steps up to beta = 8 run on coarser voxels (1.5x the
  fine size, at least half the minimum thickness: 1 mm for a 2 mm minimum,
  3.4x fewer voxels). The design is then resampled and the run continues on
  the fine voxels from beta = 8.

### 17.21 Adaptive projection steps and early solver tolerance

- **Adaptive projection steps:** with a fixed schedule, every projection step
  (beta = 1, 2, 4, 8, 16) lasts 25 iterations, although most steps settle
  sooner. With `betaMinEvery` = 8, beta doubles once at least 8 iterations
  have run at the current value and the minimised quantity varied by at most
  0.5 % over the last 3. The 25 iterations remain the upper bound.
- **Early solver tolerance:** while the design is still forming (penalty ramp
  and beta < 8) the linear solves stop at a relative residual of 1e-3
  (`solverRtolEarly`) instead of 1e-5, in the iterations where the design
  moves most and small sensitivity errors matter least. The later iterations
  and every analysis after the run use 1e-5. Whether the result is unchanged
  is measured on the speed benchmark (docs/SPEEDUP_OPTIONS.md), not assumed.

### 17.22 Minimum thickness together with support-free printing

With the overhang filter (17.11) the part that is built is the printed
density xi = AM(H(rho~)), not the blueprint H(rho~). The length-scale
constraint (17.17) was evaluated on the blueprint's filtered density rho~.
Where the overhang filter caps a voxel (printed = smooth-min(blueprint,
support below)), blueprint material changes neither the printed volume nor
the stiffness, so the constraint could be met by thickening the blueprint
there for free. Once the material below grew, that material became supported
and was printed. On the printable wall bracket (15 %, 3 mm minimum) the volume
ended at 0.233 against the 0.15 limit (docs/progress/improvements.md #11).

The rule is now applied to what is printed. The printed density is filtered
again with the same filter, rho^ = F(xi), and the constraint is evaluated on
rho^:

    g = g_Zhou(rho^),   dg/dx = F^T P'(rho~) AM^T F^T dg/drho^

This is the same chain as for the compliance, with one more filter
transpose. Without the overhang filter nothing changes.

The calibration still holds. A printed slab exactly one minimum thickness
thick, filtered by the conic filter of radius R = minimum, has the ridge value
13/16 = 0.81 at its centre, so it passes eta_e = 0.75. It fails at about 0.9x
the minimum. The gradient is checked against finite differences
(test_min_thickness part 2).

The constraint is switched on at beta >= 8 when both rules are on, as for
minimum volume. From beta = 1, MMA traded the volume limit for the rule while
the design was still grey (volume 0.160).

Measured on the wall bracket (15 %, 3 mm minimum, 1 mm voxels):

| variant | volume | g (limit 1e-6) | surface under 2.5 mm |
|---|---|---|---|
| overhang rule only | 0.1501 | - | - |
| thickness rule only | 0.1500 | 1.0e-6 | 0.14 % |
| both, rule on the blueprint (before) | 0.233 | 1.5e-6 | 0.42 % |
| both, rule on the printed density, beta >= 8 (now) | 0.1503 | 2.3e-6 | 3.5 % |

Rejected variants:

- the rule on the blueprint with beta >= 8: volume 0.166;
- charging the volume on the blueprint: volume 0.273, g 2.9e-4;
- no stop while g > 1.05 eps: g stayed at 2.3e-6 for 170 more iterations.

**What is left.** The rest of g sits mostly in the layers just above the
build plate:

- At the plate face, the filtered density of a member's foot is about 0.5,
  because the padded normalisation (17.16) counts empty space beyond the face.
- The overhang filter's smooth maximum lets the printed density recover by
  only ~4 % per layer (5^(1/Q) for five equal values).
- So a grey foot greys out the next ~6 layers of every member standing on
  the plate.

The setup check says so as a tip.

### 17.23 Export surface: terraces and seams

Two artefacts of the export (docs/progress/improvements.md #4), measured by
test_export_quality on a shallow (~5 degree) plate through a boss:

**Terraces.**

- A shallow surface of a voxel design is a staircase: a 5 degree slope steps
  one voxel every ~11 voxels, and the filter leaves a ripple of ~0.2 voxel.
- Taubin smoothing keeps such long waves by design: its pass band
  (k_pb = 1/lambda + 1/mu ~ 0.11) holds every wavelength longer than ~19
  mesh edges.
- Constrained smoothing removes them, as in constrained surface nets:
  - plain Laplacian passes (100 x detail^2);
  - no vertex moves more than half a voxel, the resolution of the voxel
    design itself;
  - only where the surface is flat, by two tests together:
    - its vertex normal is within 5 degrees of its neighbours' (none
      beyond 10);
    - the density field's isosurface curvature kappa = div(grad rho / |grad
      rho|), computed on the voxel grid and averaged (signed, weighted by
      |grad rho|) over +-2 voxels, is below 0.2 per voxel (none above 0.3).
- The curvature average tells terraces from members. A terrace step's
  convex edge and concave foot cancel; a member of radius r keeps 1/r. So
  members under ~3.3 voxels in radius are left alone.
- Each test alone failed:
  - the normal test let a 6 mm rod shrink 8 % (test_generate part 4);
  - the curvature test alone, or a tighter curvature limit, let the plate
    drift +2.0-2.7 % in volume where partly weighted vertices border fully
    smoothed ones.

**Seams.**

- Where a generated member meets a boss, the field was max(density,
  feature ramp). That max creases at an angle to the sampling grid, and the
  isosurface rendered the crease as a zigzag.
- A polynomial smooth max (blend width 0.5 in density) makes a small fillet
  instead. At 0.25 the fillet is smaller than the sampling step and stays
  jagged.
- The fillet band is no longer pinned during smoothing.
- Away from features the smooth max leaves the 0.5 level unchanged. Holes,
  clear zones and keep-outs stay sharp.

**Result** (baseline -> now):

| measure | baseline | now |
|---|---|---|
| plate normals, RMS | 10.1 deg | 1.5 deg |
| plate height, RMS | 0.22 mm | 0.04 mm |
| seam roughness (95th percentile of the umbrella Laplacian / edge) | 0.60 | 0.17 |
| volume | | +0.3 % |
| 3 mm rod volume | | +0.8 % |

On the wall bracket with a 3 mm minimum:

| measure | before | now |
|---|---|---|
| export volume vs field | +1.70 % | +1.26 % |
| safety factor | 7.17 | 7.77 |
| surface under 2.5 mm | 0.14 % | 0.32 % |

### 17.24 Bolt-path clear zone per hole

`keep_clear` on a hole used to clear a hole-diameter cylinder along the whole
axis, both ways. A skewed hole through a shell then cut a long slot where no
bolt goes.

Per hole, `head_side` (+1 / -1) now clears only the bolt's own room:

- the bore through the boss;
- on the head side, a cylinder of `head_dia_mm` (default twice the hole)
  reaching `head_clear_mm` beyond the boss face (head plus tool);
- on the other side, the shank at hole diameter reaching `shank_clear_mm`
  (the thread into the mating part, or a nut).

`head_side` 0 keeps the old behaviour, which is also the default, so existing
setups are unchanged.

### 17.25 Printed-mass estimate (walls and infill)

The mass reported so far is the solid volume times the density. A slicer
prints solid walls (perimeters, top and bottom layers) and fills the inside
sparsely, so the printed part is lighter. The estimate takes everything
within `print_wall_mm` (default 0.8 mm: two 0.4 mm perimeters) of the
surface as solid and the rest at `print_infill` (default 15 %):

    V_printed = V_shell + infill * V_core

Method (core/printed_mass.cpp):

1. Sample the exported mesh's inside on a grid of spacing s = wall / 3,
   coarser if that would exceed 30 M samples.
2. Exact Euclidean distance transform (Felzenszwalb and Huttenlocher):
   for every inside sample, the distance D s to the nearest outside sample.
3. The surface lies between that outside sample and the inside one, so the
   depth is at most D s. If D s < wall, the sample is shell. If D s >= wall
   + sqrt(3) s (a sample diagonal of margin), it is core. In between, the
   exact distance to the mesh decides.
4. Split the mesh's exact volume in the sampled shell / core ratio, so the
   staircase of the sampled total cancels.

Taking the depth as (D - 1/2) s instead, which is right for an
axis-aligned wall, put 5 % too much shell into a cylinder. Near a curved
or oblique wall the nearest outside sample is closer than half a sample
beyond the surface.

Validation (test_printed_mass; criteria fixed first): cube, 4 mm plate,
cylinder (256-gon) within 2 % of the exact offsets (results: exact, 0.04 %,
0.14 %); a 1.2 mm plate, thinner than two walls, prints solid. A
317 k-triangle bracket takes 1.9 s (four samples per wall: 4.7 s, same
result).

The analysis itself assumes solid material. Where much of the volume is
deeper than the walls, the printed part is less stiff and less strong
than reported. The report then says so and gives the wall thickness that
would print the part solid (the deepest point, within a sample).

### 17.26 Hook feature: an open arc around a bar

A part that hangs on a bar needs a hook, not a ring: it has to come off
again. The hook is the outside cylinder (diameter `boss_mm`) along the
bar, cut to a wedge of `arc_deg` around `axis` (the middle of the arc).
The exact 2D wedge distance (distance to the boundary ray) times the
cylinder's distance keeps the signed distance usable for the export's
smooth union.

Two void zones belong to it:
- the bar: the bore (`hole_mm`), along the whole bar when `keep_clear`;
- the opening: a channel as wide as the bore, from the bar's centre away
  from the arc, out past the outside diameter by the bore radius.

Voids win over material, so the optimizer can never close the hook into a
ring there. Keep-outs beyond that are up to the setup. The test bracket
keeps the space behind and under the bars empty, so it can be lowered onto
both bars.

Supports and loads act on the inside surface where the bar bears. These
are the nodes that touch the bore, lie within 0.75 voxel of its radius,
and lie within `contact_deg` (full width; 0 = the whole arc) of
`contact_dir`. A real hook only presses on the bar, but the support also
holds the part from moving away from the bar. The bearing zone should
therefore be where the reaction actually points.

On the test bracket that is the top-back of the top bar, about 30 degrees
from vertical: the weight's moment pulls the hook forward while the
bracket leans back on the bottom bar. On the saddle only the
front-to-back direction is held, so it slides freely up and down.

Validation: test_hook (criteria fixed first). Every hook voxel lies in
the arc, and the volume is within 0.4 % of the analytic annulus sector
(limit 3 %). The bar and the opening hold no material. The support nodes
lie only in the bearing zone and cover it across its width. The fields
survive save and load, and a 360-degree arc is an error.

### 17.27 Print orientation at any angle, and print-ready files

The 26 directions of 17.19 miss the strongest orientation when it is
tilted. Candidates:
- 1650 directions spread evenly over the sphere (Fibonacci lattice, about
  5 degrees apart);
- the 26 of the cube;
- every direction that puts a flat face of at least 20 mm^2 on the plate.
  Triangles are grouped by normal to 0.1 degree, and the build direction
  is -normal.

Support (17.19) is scored exactly for all of them, in parallel.

Strength has two stages:

1. **Estimate.** For every candidate, the largest layer failure index
   (12.7) at voxel centres away from supports and loads. There is no
   extrapolation, so this is a fraction of a second for 1700 directions.
   Around the three strongest, 8 neighbours each, 2.5 degrees away.
2. **Exact.** The surface-extrapolated check of 12.7 for:
   - the 12 best by support;
   - the 24 best by support whose estimate is at least 0.9 x the required
     safety factor;
   - the 8 strongest by estimate.

Offered:
- **easiest**: the first of the exactly checked ones, in support order
  (standing on a face first), that reaches the required safety factor;
- **strongest**: the highest exact safety factor.

If no orientation reaches the requirement, easiest = strongest. A design
made printable for one direction (`overhang_dir`) keeps that one.

The safety factor of the easiest is the final part's safety factor: the
volume search and summary.json use it. "Predicted to break at about S x
the loads" is that factor. It is linear-elastic, with the material's
typical strengths, and it is what the printed test checks.

**Print-ready files.** For each offered orientation the exported part is
rotated by the smallest rotation that takes the build direction to +Z
(Rodrigues), lowest point at z = 0, centred on x = y = 0. That is the
orientation encoded in the STL itself. The 80-byte binary header names it
too (`topopt print-ready: plate at z=0, build +Z (was up ...)`), but
slicers ignore headers; the geometry is what they keep.

Files written next to the export:
- `<name>_print_easiest.stl`;
- `<name>_print_strongest.stl`, when the strongest is more than 1 degree
  from the easiest;
- `<name>_print.txt`: the orientations, the predicted strength and the
  OrcaSlicer steps.

OrcaSlicer keeps an imported file's orientation. It must not be
re-oriented with Auto orient or Lay on face. A tilted orientation stands
on a point or an edge, so it needs supports and a brim.

The app draws the build plate of the selected orientation as an orange
grid under the part, with an arrow along the build direction and the label
"BUILD PLATE ...: this side down".

### 17.28 Buckling (`src/gpu/buckling.cpp`)

**Why.** The strength checks (12, 12.7) are linear static: stress grows in
proportion to the load and the part fails when the material does. A slender
member under compression fails differently: at some load it bows out
sideways and folds, long before its material yields. The first printed test
bracket (samples/bar_hook_bracket, 10 kg, predicted to break at 2.56 x by
strength) started folding at about 15 lb (6.8 kg) and then broke. Its thin
side-frame struts (2.3 to 3.8 mm, 50 to 90 mm long) were the weak point the
strength check could not see.

**Linear buckling.** The loads are applied once (the usual static solve).
The stress of every voxel at its centre, sigma, scaled by the voxel's
modulus (the force it carries), gives the geometric stiffness

    K_G = sum_e  h * sum_ij sigma_ij  int_unit-cube dN_a/dxi_i dN_b/dxi_j  (x I3)

(2x2x2 Gauss, exact for the trilinear voxel). Tension stiffens a member
against bending, compression softens it. The part buckles at the lowest
positive load factor lambda of

    (K + lambda K_G) phi = 0,

phi being the shape it folds into. Voxels softer than 1e-3 of the solid
carry no K_G (empty design space would otherwise form spurious modes).

**Solver.** Lanczos iteration on A = -K^-1 K_G, which is self-adjoint in the
K inner product; its largest eigenvalue mu gives lambda = 1/mu. Each step is
one multigrid solve of K on the GPU (relative residual 1e-9) and one K_G
product on the CPU (8 colours of voxels that share no node, so the scatter
needs no locks). The basis is K-orthonormalised twice per step, and the
factor comes from the eigenvalues of the projected matrix Q^T (-K_G) Q.
That is a true Rayleigh quotient whatever the solve accuracy, so the factor
converges from above. It stops when the residual estimate of the lowest
mode is below 1e-3 relative. The columns below converge in 4 or 5 steps.
In tension there is no positive mu: "does not buckle".

**Resolution.** Trilinear voxels are too stiff in bending when few span a
member. On a square cantilever column, against Euler with Engesser's shear
correction (test_buckling), the error was +14 % at 2 voxels across, +3.7 %
at 4 and +1.1 % at 8. That is an error falling as h^2.

Partial-volume voxels on a round column were worse: +16.8 % at 5 across,
against a tolerance of 10 % set before the run, which it failed. At 10
across it was +3.0 %.

Hence two measures:
- **A finer model for the check.** The voxel size is the coarsest integer
  division of the part's voxel that puts 4 voxels across the thin members
  (the 5th percentile of the wall thickness by area, 17.14). It is capped
  at about 800 000 voxels. The setup is voxelized again at that size, and
  only voxels inside the exported mesh plus the keep-solid ones (supports,
  loads) are in the model.
- **Richardson extrapolation.** Models at v and 2v give
  lambda = (4 lambda_v - lambda_2v) / 3. This is used only when it behaves
  like the h^2 error: the coarse factor is above the fine one and the
  correction is under 25 %. Tolerances were set before running:

  | case | voxels across | single model | extrapolated | tolerance |
  |---|---|---|---|---|
  | square column | 4 and 8 | +1.1 % | +0.2 % | 1 % |
  | round column (mesh) | 5 and 10 | +3.0 % | -1.6 % | 3 % |
  | 6 x 12 bar turned 30 degrees (mesh, new case) | 6 and 12 | +7.2 % at 6 | +0.4 % | 3 % |

**What it is and is not.** Linear buckling is the bifurcation load of the
perfect part. It ignores:
- crooked members and printing flaws;
- the bending that an off-centre load causes before the fold;
- the material softening near yield.

So real parts fold somewhat earlier; 10 to 30 % is common for frames, more
for thin shells. The modulus enters linearly. Printed PLA is often softer
than the 3500 MPa of the library entries, and the factor scales with the
modulus actually printed.

**Reported.**
- The final-part report: per load case "buckles at about F x the loads"
  and where the mode moves most; "Predicted failure ... by material
  strength / BUCKLING"; a warning when F is below the required safety
  factor.
- The part's safety factor (warning, summary.json `final_part.buckling`,
  the volume search, the app's headline) is the lower of strength and
  buckling. The search for the lightest part with safety factor S therefore
  adds material until it neither breaks nor buckles at S.
- `_print.txt` gets a buckling paragraph.
- `topopt_cli buckling <setup> <part.stl>` checks an exported part alone.
- `--no-buckling` skips it.

It costs about a minute on the test bracket: 750 000 triangles,
0.33 / 0.67 mm voxels.

**The first test bracket.** It is predicted to buckle at about 1.30 x
(13 kg), in the lower side-frame strut next to the bottom bar. With the
hook's grip on the bar narrowed from 120 to 30 degrees the prediction is
1.26 x. The test folded at about 0.68 x. The remaining factor of about 1.9
is in line with:
- a printed modulus of about 2300 MPa instead of 3500 (x 0.66);
- an imperfection knock-down of about 20 %.

Neither has been measured yet; the material entry is unchanged.

Validation (test_layer_strength parts 5 and 6; criteria fixed first):
- **Bar under 10 MPa (pull).**
  - Strongest: layers containing the bar's axis, safety factor
    5.000 = 50 / 10 (limit 1 %).
  - Easiest: lying on its 60 x 10 face with no overhang, also 5.000.
  - Required 6: easiest = strongest.
  - Isotropic: the part's safety factor.
- **Rotation.** Up maps to +Z to 1e-16, the lowest z is 0, and volume and
  height are unchanged. A file read back sits on z = 0.

### 17.29 Volume fraction of the free space

The optimizer limits the mean density over the whole envelope, and the
features (always full) count towards it. So a volume fraction of 0.15
left only 0.15 - share for the generated material. On the bar-hook bracket
the features take 5.6 % of the envelope, which leaves 9.4 %. That is not
what a user means by "use 15 % of the space".

With `volume_fraction_of: "free_space"` the setup's value f is a share of
the room around the features. effectiveSettings hands the optimizer

    volfrac = share + f (1 - share),

where share is featuresShare (fill-weighted, as the optimizer counts it).
The optimizer, the coarse stage and the search work in envelope terms as
before. Reports give both numbers ("volume fraction 0.1508 (10.00 % of the
free space)"). With this option the features can never exceed the budget.

Defaults:
- Setups made in the app (new, templates, examples) use free space.
- Files without the key keep the old meaning (`envelope`), so earlier parts
  and the validation runs come out the same.

test_hook part 6 checks the conversion, the inverse and the save/load.

### 17.30 Expected failure: what limits the part, and where

The report leads with one plain statement, the same in the CLI, the app's
results ("Expected failure") and `_print.txt` (describeFailure,
src/core/print_export.cpp):

    EXPECTED LIMIT: about L x the design loads (load case: F N = m kg, so
    about L F N = L m kg).

L is the lower of two limits:
- **Breaking:** the material's strength, printed the recommended way. The
  layer-aware factor of 12.7 (or von Mises, isotropic) and its peak
  location away from supports and loads.
- **Buckling:** 17.28, with the spot where the mode moves most.

Each is named by the nearest feature, when within 8 mm of its body, and its
coordinates. The second limit is listed after the first. For buckling there
is a realistic range: 0.7-0.9 x L, the 10-30 % that real frames fold early.
The first printed bracket folded at 0.80 x its modulus-corrected
prediction. The app marks both spots in the 3D view: red is folding,
orange is breaking.

**Print orientation with buckling.** Buckling does not depend on the print
orientation: the analysis uses the isotropic modulus. So an orientation
holds min(strength, buckling). choosePrintOrientations takes the buckling
factor:
- **easiest** is the least support whose capped value reaches the required
  safety factor;
- if none can, the least support that reaches the best capped value of any
  orientation. When buckling is below every strength, that means the least
  support whose strength is not below the buckling factor; tilting the
  part for strength then gains nothing;
- **strongest** stays the strongest by material strength. Its notes say
  that buckling caps it too.

The CLI and app run buckling before choosing (applyBucklingToPrint).

### 17.31 Lightest part within limits, with buckling (superseded by 17.32-17.33)

The first version had no buckling in the optimizer. A buckling shortfall was corrected only through
the stress limit, scaled by sqrt(SF / S), up to four passes. A compressed member's stress goes as
1 / A and its buckling load as A^2 at a given shape. The user's test showed why this was weak: the
stress limit adds material wherever stress is high, not where the part folds.

### 17.32 Buckling constraint in the optimizer (`pipeline.cpp`, `buckling_model.cpp`)

Each load case gets one constraint, switched on once beta >= 8 (`bucklingBetaStart`). On a grey
design the modes are not those of the final part.

    S_b * M <= 1,   M = (sum_j mu_j^P)^(1/P),

over the 3 lowest modes, with P = 16 and mu_j = 1 / buckling factor. The p-norm is at least
max mu_j and smooth when modes cross or are close. S_b is the required factor.

**Model.** K is the optimizer's (E_min + x^p (E0 - E_min)). K_G is built from the stress of the
modulus relG = fill x^p, with no E_min. Near-empty voxels therefore carry almost no geometric
stiffness, so there are no spurious modes in the void (Ferrari & Sigmund 2019 do the same).

**Modes.** Lanczos as in 17.28 on the first evaluation, inner solves at relative residual 1e-5,
started from the sum of the last modes when there are any. Between Lanczos runs, the cheap update
is one step of block inverse iteration from the last modes X: Y = K^-1 (-K_G) X, then
Rayleigh-Ritz on span[X, Y].
- The update's solves start from mu_j X_j. That guess is exact for an eigenvector, and unlike the
  last step's solution it keeps this step's order and sign of the modes.
- They are solved only to bucklingTol (1e-3). Rayleigh-Ritz applies K and K_G exactly, so a looser
  solve gives a slightly poorer search space, never a biased value.
- The adjoint is also solved to bucklingTol, so its error enters the gradient at that relative
  size.

test_buckling part 7 checks this at the optimizer's settings against a tight reference (M within
0.5 %, gradient within 2 % of its largest component, cosine >= 0.999).

**How often Lanczos runs.** At each periodic Lanczos, the cheap update is also computed at the
same design. If the two lowest factors agree within 1 %, the interval doubles (10, 20, 40 at most);
otherwise it goes back to 10. On the bar-hook bracket the two agreed within 0.01-0.40 % at every
check. Over 9 consecutive updates, a full Lanczos after each one found the update within 0.05-0.32 %
(`TOPOPT_BUCKLING_CHECK=2` prints that comparison; `=1` prints the periodic one). Two extra
"guard" vectors carried in the update brought this to 0.01-0.08 %, but cost 23 % more time, so
they were left out.

A correction rerun (17.33) starts from the design just found. It takes over that run's modes and
starts with the cheap update instead of a cold Lanczos.

`TOPOPT_PROFILE_BUCKLING=1` prints where each evaluation's time went. On the bracket (1.08 M
voxels), 95 % of it was in the stiffness solves; the K and K_G products on the CPU took under 0.6 s.

**Sensitivity.** For a K-normalised mode,

    d mu = phi^T (-dK_G/dx - mu dK/dx) phi - w^T (dK/dx) u,
    K w = d/du [ phi^T (-K_G(u)) phi ].

The last term is how the stress, and so K_G, changes with the static displacement u. One adjoint
solve covers all modes: the adjoint loads are summed with the p-norm weights
(mu_j / M)^(P-1). The result is chained back through the projection and the density filter like
the other constraints.

**Checked against finite differences** (test_buckling part 6, tolerance set before the run). The
case is a 3 x 5 x 30 cantilever column of random density 0.4..1, with filter radius 1.5 voxels, at
8 voxels. All 8 agree to within 1.2e-4 relative, most 1e-5 or better; the limit was 2 %. On a solid
column the optimizer's factor equals the final check's to 1e-9.

**Stopping.** No convergence stop while the buckling constraint is violated by more than 1 %, or
within 10 iterations of switching it on.

**Defaults.** Generated parts with minimum volume and a required safety factor S get S_b = S.
`--no-buckling`, or `bucklingFactor < 0` in the settings, switches it off.

### 17.33 Correcting a lightest-part run

The optimizer's voxel model and the final check differ: the final check uses finer voxels and
extrapolation (17.28), plus the smooth exported surface. After each run, correctLimits looks at the
final part's strength s and buckling b:

- **Done** when min(s, b) is in [0.98 S, 1.10 S].
- **Below the target:** s < 0.98 S scales the stress limit by s / S. b < 0.98 S scales the buckling
  target by S / b, capped at 1.5. So a buckling shortfall is now edited by the buckling constraint
  itself, which adds material where the part folds.
- **Stronger than needed:** min > 1.10 S loosens both, by up to 1.5 on the stress limit and down to
  0.7 on the buckling target. Material then comes off until one of them holds the part.

Each correction reruns from the design just found (p at its end value, beta 8), at most three
times. test_volume_search part E checks the rule.

