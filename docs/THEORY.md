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

---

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

## 8. What the validation does and does not establish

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
