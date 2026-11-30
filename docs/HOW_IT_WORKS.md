# How Topology Optimizer works: an explainer for interviews

This document explains what the program does, how it is built and why it was
built that way. Part A gives a working understanding of every piece in plain
terms. Part B goes deep into the methods and the design decisions, including
the mistakes found along the way and how they were caught. Part C collects
likely interview questions with short answers.

Detailed derivations with equations are in `docs/THEORY.md` (section numbers
are given as "THEORY x.y"). Measured results are in `docs/MILESTONES.md`.

---

# Part A: The essentials

## A1. The one-paragraph pitch

Topology Optimizer is a desktop program (plus a command-line tool) that
designs 3D-printable mechanical parts automatically.

1. You describe what a part must connect and withstand: mounting holes,
   plates, the loads in each situation, the space it must avoid.
2. The program finds the shape that uses material most efficiently, using
   finite-element analysis and gradient-based optimization on the graphics
   card (GPU).
3. It exports a smooth, watertight STL file, and checks that final shape
   again for stresses, safety factor, deflections, wall thickness and print
   orientation.

A typical part (about 2 million design cells) takes 2-5 minutes on a laptop
GPU.

## A2. What "topology optimization" means

Normal CAD: a person draws a shape, then checks whether it is strong enough.
Topology optimization reverses this: you give the *requirements*, and the
computer decides where material should be.

The method used here, **SIMP** (Solid Isotropic Material with Penalization),
is the standard one in engineering. It works like this:

1. Fill a box with small cubes (**voxels**).
2. Give each voxel a *density* between 0 (empty) and 1 (solid).
3. Compute how the whole box deforms under the loads (finite-element
   analysis).
4. Compute, for every voxel, how much the stiffness would change if it had a
   bit more or less material (the **sensitivity**, or gradient).
5. Move material from where it helps least to where it helps most, keeping
   the total amount fixed (or the stress below a limit).
6. Repeat 100-300 times. Intermediate densities are penalized, so the design
   ends up black-and-white: solid or empty.

The result is the organic, bone-like shape these parts typically have:
material sits only along the load paths.

## A3. The two ways to use it

- **Generate a part** (main mode). Place *features* (hole mounts, bolt
  patterns, pads, tubes, blocks) and *keep-outs*, define load cases (supports,
  forces, torques, masses under accelerations), pick a goal. The program
  creates the whole part.
- **Optimize an existing part.** Load a STEP or STL file, click faces to mark
  supports and loads, and the program removes unneeded material inside it.

Both modes share the same physics engine.

## A4. The technology stack, and why each piece

| Piece | What it is used for | Why this choice |
|---|---|---|
| **C++20** | All program logic: geometry, setup, optimization control, file I/O, the app | Performance and direct control of memory; the language of the numerical and graphics libraries used (Eigen, OpenCASCADE, ImGui) and the host language of CUDA. C++20 for current language features such as structured bindings and `constexpr` helpers. |
| **CUDA** (NVIDIA GPU programming, `.cu` files) | The heavy numerics: the finite-element operator, multigrid solver, filters, sensitivities, the MMA update | One optimization step touches every voxel many times. A GPU does thousands of these in parallel, and the memory bandwidth (the real limit for this kind of computation) is several times a CPU's. The structured voxel grid maps naturally onto GPU threads. |
| **Dear ImGui** + **GLFW** + **OpenGL 3** (+ **glad**) | The desktop app: panels, buttons, the 3D view | ImGui is an *immediate-mode* UI: the interface is redrawn from the program state every frame, so there is no separate UI model to keep in sync with the data, which is ideal for an engineering tool whose state changes constantly during a run. GLFW gives a portable window and input, OpenGL draws the 3D view, glad loads OpenGL functions. All small and dependency-light. |
| **Eigen** | Sparse Cholesky solve on the coarsest multigrid level (CPU, double precision) | Standard, robust, header-only linear algebra; the coarsest problem is small enough that a direct solve is fastest and exact. |
| **OpenCASCADE** | Reading STEP CAD files (existing-part mode) | The only mature open-source STEP kernel. Optional (a large build), switched off for builds that only need STL. |
| **nlohmann/json** | Project files (`.generate.json`, `.topopt.json`), result summaries | Readable, diffable text files that both people and other programs (including AI agents) can write. |
| **CMake + Ninja + vcpkg**, MSVC, CUDA 13 | Build system and dependency management | CMake is the standard for C++/CUDA projects; Ninja builds fast in parallel; vcpkg pins and builds all third-party libraries reproducibly. |
| **Python** (NumPy, SciPy, Matplotlib, Pillow) | Validation and analysis only: an independent port of the published *top3d* reference code, plotting, image processing for reports | Fast to write and easy to trust as an independent check; never part of the shipped program. |

## A5. How the code is organized

```
src/core/   CPU code with no GPU dependency: geometry (features, keep-outs, voxelization,
            isosurface, smoothing), setup and file I/O, the reference CPU implementations used
            by tests, MMA (CPU reference), checks and diagnostics, orientation, wall thickness
src/gpu/    CUDA kernels and their host-side drivers: solver (multigrid-PCG), pipeline
            (filter -> projection -> analysis -> sensitivities), optimizer (continuation,
            constraints, MMA on the GPU), analysis (stresses, final-part verification)
src/cli/    topopt_cli: the headless command-line program (used by tests, benchmarks, agents)
src/app/    topopt_app: the desktop application (ImGui), runs the GPU work on a worker thread
tests/      40 test programs (about 6 700 lines); each states its pass criteria before running
validation/ Python reference implementation (top3d port) and reference results
docs/       THEORY (methods), MILESTONES (measured results), manuals, progress reports
```

About 15 000 lines of C++/CUDA in `src/`. The split matters:

- `core` can be compiled and tested without a GPU;
- `gpu` is the only place that knows about CUDA;
- the CLI and the app are thin layers over the same engine, so anything that
  works headless works in the app.

## A6. What happens when you press "Generate"

1. **Check the setup.** Every load case must hold the part, features must
   not be too small, the material budget must exceed the features. Problems
   are shown as cards with "how to fix it".
2. **Build the voxel model.** The envelope (box around the features plus
   margins) is divided into voxels and each voxel is classified:
   - **feature** (always solid);
   - **design** (free to optimize);
   - **outside** (keep-outs, bolt paths, beyond the envelope).

   Supports and loads are attached to each feature's interface nodes (e.g.
   a hole's wall).
3. **Coarse stage.** For large parts, the early iterations run on a coarser
   grid (fewer voxels), because the rough layout does not need fine detail.
4. **Optimization loop.** Each iteration:
   - filter the densities, then sharpen them (projection);
   - solve the elasticity equations for every load case on the GPU;
   - compute objective, constraints and their exact gradients (adjoint
     method);
   - update all densities at once with MMA.

   Penalization and sharpness are raised gradually (continuation).
5. **Clean-up.** Remove floating material, enforce the minimum member
   thickness.
6. **Build the surface.** Extract an isosurface from the density field,
   smooth it, and merge in the *exact* feature surfaces (round holes stay
   round).
7. **Final-part check.** Re-analyse the exported shape with partial-volume
   voxels, extrapolate stresses to the surface, compute the safety factor
   away from support singularities. Measure wall thickness by ray casting,
   score print orientations.
8. **Export** the STL and report everything.

## A7. Key numbers

| | |
|---|---|
| Problem size | up to ~2-3 M voxels, 6-9 M unknowns, on a 6 GB laptop GPU (~0.7-1.2 GB used) |
| Time per run | 2-5 min for a 2 M-voxel part, after a measured 4x speed-up |
| Solver | ~10-60 multigrid-preconditioned CG iterations per solve |
| Validation | 40 test programs. Gradients checked against finite differences; the solver against analytic beam theory; the whole optimizer against the published top3d code; stresses against the Kirsch solution for a plate with a hole |

## A8. Vocabulary in one line each

| Term | Meaning |
|---|---|
| Finite elements (FE) | Splitting a body into small pieces (here: cubes) and solving the elasticity equations on them. |
| Compliance | Work done by the loads; lower means stiffer. The classic objective. |
| SIMP | Stiffness = E_min + rho^p (E - E_min); p = 3 makes intermediate densities uneconomical. |
| Density filter | Each voxel's effective density is a weighted average of its neighbours; prevents checkerboards and sets a minimum feature size. |
| Heaviside projection | Pushes filtered densities to 0 or 1 with a smooth step that is sharpened over the run. |
| Adjoint method | Gets the gradient of a result with respect to all 2 million densities at the cost of one or two extra solves. |
| MMA | Method of Moving Asymptotes: the standard optimizer for this kind of problem, handles several constraints. |
| Multigrid | Solves on a hierarchy of grids; makes the solver's effort nearly independent of the grid size. |
| PCG | Preconditioned conjugate gradients: the iterative solver multigrid accelerates. |
| von Mises stress | A single number for the stress state; compared with the yield strength. |
| Safety factor | Yield strength / peak stress. |

---

# Part B: Deep dive into the processes and the decisions

## B1. Why voxels and not an unstructured mesh?

**The decision:** a structured grid of identical cubic 8-node (trilinear
hexahedral) elements.

**Why:**

- **One element matrix for everything.** Every element is the same cube, so
  one 24x24 stiffness matrix `KE0` serves all elements, scaled by the
  element's modulus. No per-element integration, no storage of element
  matrices.
- **Matrix-free on the GPU.** `y = K x` can be computed node by node by
  gathering from the 8 surrounding voxels (THEORY 3.1), without assembling a
  sparse matrix. An assembled matrix would need 81 non-zeros per row, about
  4 GB at 2 M voxels. Matrix-free needs one float per voxel.
- **Geometric multigrid comes almost free.** Coarser grids are made by merging
  2x2x2 voxels; interpolation is trilinear.
- **Topology optimization wants a fixed grid anyway:** densities live on
  voxels and the shape emerges inside the box.

**The cost**, and how it is handled:

- curved surfaces become staircases;
- features thinner than ~3 voxels are poorly represented.

The program refines the voxels when a minimum member thickness needs it (at
least three voxels across a member). Its final check does not trust the
staircase: it re-analyses the smooth exported surface with partial-volume
voxels (B9).

## B2. The solver: multigrid-preconditioned conjugate gradients

Each optimization step needs the displacement field for every load case:
solve `K u = f` with millions of unknowns, 200 times per run. This is ~85 %
of the run time, so it dominates every design choice.

- **Conjugate gradients (CG)** is the standard iterative method for
  symmetric positive definite systems. On its own its iteration count grows
  with grid size and material contrast (void voxels are a million times
  softer than solid ones).
- **Geometric multigrid as the preconditioner** fixes that: smooth error
  components are removed on coarser grids, where they look oscillatory again.
  The result: about 10-60 iterations per solve, almost independent of
  problem size.
- **Chebyshev smoother.** It needs no dot products, which matters on a GPU:
  global reductions are expensive. It is a fixed symmetric operator, which CG
  requires of its preconditioner. Chebyshev needs an upper bound on the
  operator's eigenvalues. Instead of the usual power iteration (an estimate
  that can be wrong), the code uses a *provable* bound from one 24x24
  eigenvalue problem on the element matrix. It holds for any density
  distribution and any boundary conditions (THEORY 3.3). A smoother that can
  never diverge removes a whole class of rare failures.
- **Coarsest level:** sparse Cholesky in double precision on the CPU (Eigen),
  exact and cheap at that size.
- **Semi-coarsening:** thin parts (e.g. a 2-voxel plate) would stop
  coarsening early. The hierarchy then keeps halving only the axes that can
  still be halved, with box-shaped elements (THEORY 3.6).
- **Storing only the part:** voxels outside the part carry no unknowns. Each
  grid level keeps index maps between the full grid and a compact list of
  the part's voxels and nodes, so memory and kernel time scale with the part,
  not with its bounding box (THEORY 16).

**A precision story worth telling.** The plan was single precision (float32)
throughout, because consumer GPUs are much slower in double. The tests
showed:

- the tip deflection of a slender beam was off by **22 %**, while the solver
  reported convergence to 1e-6;
- the reason: a residual computed in float cannot go below roughly the
  machine epsilon times the condition number, and slender members (exactly
  what optimized parts are made of) have huge condition numbers;
- CG's internal residual never re-checks the actual solution, so it "looked
  converged".

The fix is **mixed precision** (THEORY 3.5):

- the CG iteration in double;
- the multigrid preconditioner, the bulk of the arithmetic, in float, because
  a preconditioner only needs to be approximately right;
- the true residual recomputed in double at the end and reported.

The result matches a full-double build to all printed digits at one third of
the time. The lesson for interviews: verify against an analytic answer, not
against the solver's own convergence indicator.

## B3. Turning densities into a design: filter, projection, continuation

Raw voxel densities give checkerboards and mesh-dependent results. Three
standard tools fix that (THEORY 4):

1. **Density filter**: each voxel's density becomes a cone-weighted average
   over a radius. This gives a minimum feature size and removes
   checkerboards.
2. **Heaviside projection**: a smooth step function pushes filtered values
   toward 0 or 1. Its sharpness beta doubles during the run (1 to 32).
3. **SIMP penalization**: the exponent p rises from 1 to 3. Starting at p = 1
   keeps the problem convex-like early, so the optimizer finds a good layout
   before intermediate densities are made uneconomical.

**Continuation** (raising p and beta gradually) avoids poor local optima. The
schedule was later made adaptive for speed (B10).

## B4. Exact gradients by the adjoint method

The optimizer needs the derivative of the compliance (and of stress,
deflection and thickness constraints) with respect to every one of ~2 million
densities.

- **Finite differences** would need 2 million extra solves.
- **The adjoint method** needs at most one extra solve per constraint. For
  compliance it needs none: the derivative is `-p rho^(p-1) (E - E_min) u_e^T
  KE0 u_e`, the element's strain energy.

The derivative is then pushed back through the projection and the filter by
the chain rule (THEORY 5).

**How correctness is ensured:** every gradient (compliance, stress p-norm,
deflection, overhang filter, thickness constraint) has a test comparing it
with finite differences:

- on small problems;
- with a step-size study (the error must fall as expected);
- against an independent CPU double-precision reference (`chain_ref.cpp`),
  which the GPU result must match to ~1e-3 to 1e-7.

A wrong gradient does not crash anything. It just produces worse designs,
which is why it must be tested directly.

## B5. The optimizer: MMA on the GPU

**Optimality criteria (OC)**, the classic textbook update, is simple but
handles only one volume constraint. With projection it keeps "bouncing"
design variables at the move limit (measured on the cantilever benchmark).

**MMA** (Svanberg's Method of Moving Asymptotes) builds a convex separable
approximation of the problem around the current design and solves it
exactly through its dual. It handles any number of constraints (volume,
stress per load case, compliance, deflections, thickness) and is the
standard in the field.

MMA was first implemented on the CPU (`core/mma.cpp`, the reference) and
then on the GPU (`gpu/mma_gpu.cu`), producing the same iterates to ~1e-11.
Moving it to the GPU avoided copying 2 million values per iteration between
GPU and CPU.

## B6. Constraints and what each one is for

| Constraint | What it does | Method |
|---|---|---|
| **Volume / mass budget** | the material budget for "stiffest part" | linear |
| **Stress** | keep von Mises below a limit | Local stress constraints are singular (zero-density voxels would carry "infinite" relative stress), so they are relaxed (stress x density^q) and aggregated into one p-norm per load case, with an adaptive normalization so the p-norm tracks the true maximum (THEORY 11) |
| **Compliance limit** | a stiffness requirement per load case | |
| **Deflection limits** | a feature's mean movement, optionally along a direction | adjoint load = the measurement functional |
| **Minimum member thickness** | no generated member thinner than e.g. 2 mm | geometric length-scale constraint (Zhou et al. 2015): penalizes members whose filtered density at the centreline does not reach 0.75 (THEORY 17.17) |
| **Printable without supports** | no overhang steeper than 45 degrees | Langelaar's AM filter: material must rest on material below it |
| **Symmetry / flat plate** | mirror, N-fold rotation, 2.5D | design variables are grouped and averaged; gradients are averaged over each group |

## B7. Generating a part from features

- **Features as exact shapes.** Each feature and keep-out is an analytic
  signed-distance function (cylinders, boxes, spheres in a local frame).
  That is used twice:
  - to classify voxels;
  - to put exact round holes and flat plates into the exported surface.
- **Loads on interfaces.** A force on a feature is spread over its interface
  nodes as the *smallest* set of nodal forces with exactly the requested
  total force and moment, a least-norm solution. Spikes at single nodes are
  avoided, and torques become pure couples (THEORY 17.6).
- **Masses and g-loads.** A motor or battery is a point mass on a feature.
  Each load case's acceleration (in g) turns it into a force plus a moment
  if offset.
- **Free bodies** (a drone in flight has no supports). The loads are
  balanced by the accelerations of the masses (*inertia relief*), and a
  statically determinate 3-2-1 hold removes rigid-body motion without adding
  forces. Deflections are then reported relative to a reference feature
  (THEORY 17.7).
- **A checker before every run** catches setups that cannot work, each with
  a concrete fix. Examples:
  - a single hole acting as a hinge;
  - a budget smaller than the features;
  - a keep-out cutting a boss.

## B8. From voxels to a printable file

- **Marching tetrahedra.** Each cell is split into 6 tetrahedra. Unlike
  marching cubes this has no ambiguous cases, so the surface is watertight by
  construction.
- **Taubin smoothing** (alternating shrink and inflate steps). It removes the
  voxel staircase without the steady shrinking of plain Laplacian smoothing.
  Feature surfaces are pinned and inserted exactly.
- **Export upsampling** (surface built at half or a third of the voxel size)
  and removal of sub-voxel slivers.
- **The export continues the density field beyond the envelope.** That was
  a bug fix: parts touching the envelope used to come out up to 39 % too
  light at the boundary.

## B9. Checking the final part, not the voxel model

Stresses at the voxel staircase are unreliable. Even with partial-volume
voxels, the stress at a hole 16 voxels across read 18 % low before surface
extrapolation; the plain staircase model is worse. So the program
re-analyses the *exported* shape (THEORY 12):

- **Partial-volume voxels:** each voxel's stiffness is proportional to the
  fraction of it inside the smooth surface.
- **Surface extrapolation:** stress is read at the voxel centre, one voxel
  deeper and two voxels deeper along the surface normal, then extrapolated
  quadratically to the surface. Validated against the Kirsch solution for a
  plate with a hole: within ~3-7 % for holes 16-24 voxels across, always on
  the low side, which is reported.
- **The safety factor away from supports.** A rigidly held bolt hole is a
  stress singularity of the model: the stress grows without bound as voxels
  shrink. For weeks every reported safety factor was set by that artifact.
  The program now leaves out the voxels next to supports and loads, still
  reports the full peak separately, and was validated against beam theory
  (THEORY 12.6). Story for interviews: the "weak spot" in all reports turned
  out to be the model's boundary condition, not the part. Checking *where*
  the peak was (2.2 mm from a bolt axis, on the hole wall) revealed it.
- **Wall thickness** is measured like a slicer: a ray from each triangle
  inward, with a bounding-volume hierarchy for speed (~1 s per million
  triangles).
- **Print orientation:** 26 directions scored by the surface that would need
  support.

## B10. Speed: how the 4x came about

Measured on a fixed benchmark with pass criteria set beforehand (stiffness,
safety factor, thin surface, one piece, volume); THEORY 17.20-17.21:

1. **Coarse-to-fine:** early iterations on 3.4x fewer voxels; x1.8.
2. **Adaptive projection steps:** move on when a stage has settled instead of
   after a fixed 25 iterations; x1.3-1.9.
3. **Looser solver tolerance while the design is still forming;** x1.2-1.5.
4. **Stop on a 0.1 % plateau** (the last 25 iterations had improved
   compliance by < 0.2 %).

Together: x3.8-4.1 (9 min to 2.2 min) with equal or better parts.

The full test suite caught two side effects:

- floating-material removal ran too early under the faster schedule and cut
  a load path;
- without a minimum thickness, fast sharpening froze a one-voxel diagonal
  link.

Both were fixed with explained rules (removal waits 10 final-stage
iterations; adaptive steps only with a minimum thickness).

ML-based speed-ups (a neural network predicting a starting design) were
researched and deliberately deferred. The literature shows 1.5-3x per part
after weeks of data generation, and generalization to unusual parts is the
known weak point (`docs/SPEEDUP_OPTIONS.md`).

## B11. "Lightest part that is strong enough"

Two approaches were built and compared on the same part:

- **Minimum volume with a stress constraint.** The textbook way. It needed
  three fixes to work with the thickness rule and coarse-to-fine, ran about
  45 minutes, and reached 11.9 g at safety factor 1.98.
- **Volume search with the stiffness goal.** Run the fast, robust stiffness
  optimization at a few volume fractions and judge each by the *final part's*
  safety factor. A power law extrapolates first, then log-log interpolation.
  It reached **11.4 g at safety factor 2.00** in 5 runs.

The simpler outer loop around a robust inner solver beat the more elegant
formulation in weight, accuracy and robustness, so it is the recommended
path.

## B12. The desktop app

- **Immediate-mode UI (ImGui):** the whole interface is a function of the
  current state, redrawn every frame. Panels follow the workflow (steps 1-7),
  with a live checklist of problems and how to fix them.
- **A worker thread** runs all GPU work (optimize, analyse, export). The UI
  thread only reads a mutex-protected snapshot. You can rotate the view,
  pause or stop during a run, and see a live preview of the density.
- **Scriptable** from the command line (open, run, select, choose a view,
  screenshot). The documentation screenshots and visual regression checks
  are produced that way, without a person clicking.

## B13. Validation philosophy

- **Every test states its pass criteria before it is run.** If a criterion
  fails, the cause is investigated, not the threshold loosened. If a
  criterion itself was wrong, the test says so in a comment and explains
  the revision.
- **Independent references:**
  - analytic beam theory and the Kirsch plate;
  - an independent NumPy/SciPy reimplementation of the published top3d
    algorithm (Liu & Tovar 2014). On the cantilever and MBB benchmarks the
    compliance agrees to 1e-7 in the first iterations, and the final values
    to 0.02 % (cantilever) and 1e-7 (MBB). It is a reimplementation, not the
    original MATLAB file;
  - finite-difference gradients;
  - a CPU double-precision reference of the whole optimization chain.
- **Caught this way, among others:**
  - the float32 residual floor (B2);
  - a filter-normalization bug that passed every first criterion but made
    the final part's compliance read 2.4e6 instead of ~30 (found by reading
    the printed numbers, then criteria were added);
  - export material loss at the envelope;
  - the support singularity in the safety factor;
  - the removal-timing and diagonal-link regressions after the speed-up.

## B14. Honest limitations (good to know before an interview)

- **Linear, static, isotropic material.** No layer adhesion (there is a
  conservative "across layers" material), no fatigue, creep or buckling.
- **Not every option combination is validated.** "Printable without
  supports" plus the 2 mm minimum thickness does not yet meet both
  constraints, and the voxel-model report is wrong with that option (logged
  as open items #11-#13 in `docs/progress/improvements.md`).
- **Thin walls at very low volume.** About 2 % of the surface is under 1.67
  mm at 2 % volume.
- **Bolted joints** (thread engagement, clamping) are not modelled; the
  report says so.

---

# Part C: Likely interview questions

**What does it do, in one sentence?** It turns a description of where a part
is held and loaded into an optimized, printable 3D shape, using GPU
finite-element analysis and gradient-based optimization, and verifies the
result.

**Why a GPU?** Each iteration solves the elasticity equations for millions of
unknowns several times. The computation is limited by memory bandwidth and is
perfectly regular on a voxel grid, which is what GPUs are built for. A
laptop GPU does a 2 M-voxel step in about 1-3 s.

**Why C++ and CUDA rather than Python?** The inner loops touch every voxel
many times per iteration. In C++/CUDA they are fused into custom kernels with
no interpreter overhead and full control of memory layout. Python is used
where speed does not matter: independent validation.

**Why matrix-free?** Memory: an assembled stiffness matrix for 2 M voxels is
~4 GB; matrix-free needs one float per voxel. On a fixed voxel grid every
element is identical, so the operator is cheap to recompute on the fly.

**How do you know the results are right?**

- Every component is checked against an independent reference (analytic
  solutions, a published code, finite-difference gradients, a CPU
  double-precision implementation).
- Pass criteria are fixed before running.
- The final part is re-analysed on its exported surface rather than trusted
  from the voxel model.

**What was the hardest bug?** Two good candidates:

- **The float32 residual floor.** The solver claimed convergence while
  answers were 22 % off. The fix was mixed precision.
- **The safety factor dominated by a support singularity.** Every report
  under-stated strength by 3-4x until the peak's location was checked.

**What would you do next?**

- a strength check that knows the print orientation (stress across layers,
  interlayer shear);
- fix the overhang plus thickness combination;
- a coarse-to-fine variant for the minimum-volume goal;
- possibly an ML warm start once enough solved designs exist to train on.

**What trade-off are you proudest of?** Choosing the simple, robust volume
search over the textbook stress-constrained minimum-volume formulation,
because measurement showed it was lighter, exactly on target, and more
reliable.
