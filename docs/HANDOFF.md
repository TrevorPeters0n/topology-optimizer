# Remaining work

State: all six milestones of `topopt_fable_prompt.md` are done, plus the
final-part stress analysis (THEORY.md section 12). Fourteen test programs pass
(`test.bat`, about 14 minutes). Read `docs/MILESTONES.md` for what was measured
and `docs/PLAN.md` (top) for the deviations from the original prompt.

The items below are what is left. They are ordered by value to the user (a
mechanical-engineering student who prints the parts), and each says what "done"
means. None of them needs new theory; they need careful engineering against the
existing tests.

## Ground rules this project has been run by

- **Validation is not optional and not faked.** Every numerical feature has a
  test that compares against something independent (an exact solution, a CPU
  double-precision reference, finite differences) with a stated tolerance.
- **Tolerances are written down before the first run.** When one fails, find
  out why before touching it. If it has to change, the test file records the
  old value, the measurement and the reason (see the headers of
  `test_gradient.cpp`, `test_isosurface.cpp`, `test_surface_stress.cpp`).
- **Say what was not checked.** In particular the GUI: mouse interaction cannot
  be driven from a session. Use the scripted mode (`topopt_app --project ...
  --run --screenshot out.ppm`, see BUILDING.md), convert the PPM with PIL in
  `validation\\.venv`, and look at the image.
- Units are mm, N, MPa everywhere, shown in every field and report.
- One local commit per finished piece; nothing is pushed anywhere.
- Build with `build.bat`, test with `test.bat`. The laptop sleeps when idle:
  wall-clock totals of long runs are unreliable, use per-iteration medians
  (`validation/summarize_history.py`).

## 1. Sparse voxel storage (largest practical win)

**Problem.** Memory and kernel work scale with the bounding box. The sample
bracket fills 17 % of its grid; at 0.25 mm it needs 1.9 GB for 1.5 M part
voxels in a 9.2 M-voxel box.

**Approach that fits the code.** Keep the logical structured grid and its
indexing, but store vectors only for active nodes (nodes touching an in-part
voxel) and element fields only for in-part voxels, with a dense int32 map
node -> compact index (and voxel -> compact index) per multigrid level. Kernels
iterate over compact indices and look neighbours up through the map (27 lookups
per node in `kApplyK`). Coarse levels: a coarse node is active if any of its
voxels has non-zero coarse modulus (this is already how `buildDiag` decides).
Host-side arrays (`Problem::cls`, densities in files, the app's fields) can stay
dense; convert at the upload/download boundary in `Pipeline`.

**Touches.** Every kernel in `src/gpu/kernels.cu`, `solver.cpp` (level buffers,
transfers), `pipeline.cpp`, `analysis.cpp`; `estimateGpuBytes` in
`voxelize.cpp`.

**Done when.** All tests pass with identical numbers (iteration counts
included; this is a storage change, not a numerical one); the bracket at 0.5 mm
uses about a fifth of the GPU memory it uses now (246 MB estimated today);
MILESTONES.md has before/after memory and time per iteration.

**Pitfall.** Outside-of-part voxels are not the same as void design voxels:
the former have exactly zero stiffness and no unknowns, the latter keep
`E_min` and must stay in the system.

## 2. MMA on the GPU

**Problem.** MMA runs on the CPU (multithreaded, `src/core/mma.cpp`) and is the
largest part of an iteration at 0.5-2 M voxels (about 0.8 s of a 1.05 s
iteration at 512 k).

**Approach.** With m <= 16 constraints the subproblem solver is elementwise
operations over the design variables plus reductions (sums, max) and one dense
(m+1)x(m+1) solve on the host per Newton step. Port the per-variable loops to
kernels; keep the host loop structure of `MMA::subsolve`. Keep the CPU version:
`test_mma` uses it and it is the reference.

**Done when.** A GPU-vs-CPU test shows the same iterates to ~1e-10 on the
`test_mma` problems and on one real iteration of the cantilever; `test_topopt`
and `test_stress_opt` results are unchanged to the printed digits (or the
differences are explained); time per iteration at 512 k and 2 M is reported.

## 3. "Lightest part that is strong enough" formulation

**Problem.** The stress constraint only exists as an add-on to compliance
minimisation at a fixed volume. What the user usually wants is minimum mass
subject to a stress limit (and perhaps a displacement/compliance limit).

**Approach.** Objective = volume fraction; constraints = one stress p-norm per
load case (already available, `EvalResult::stressPN`, `dStress`) and optionally
compliance <= c_max per load case (gradient = the per-case compliance
sensitivity; `Pipeline::evaluate` currently accumulates a weighted sum, it
would need per-case arrays). `MMA` already takes general m.

**Done when.** L-bracket benchmark in this formulation with the stress limit
met at convergence; a gradient check for the new objective/constraint
combination through the existing chain; option in CLI, app and project files.

**Pitfall.** Minimum-volume problems drift to "no structure" if a constraint
becomes inactive; start from a feasible design (volume fraction 1 is safest)
and expect to need the adaptive-normalization damping already in
`Optimizer::updateMMA`.

## 4. Fill fractions only where needed

**Problem.** `voxelFill` classifies sub^3 points for every voxel and caps the
total at 3e8, so above about 600 k voxels the sampling gets coarser, into the
range that was measured to be noisy (THEORY.md 12.2).

**Approach.** Classify at voxel resolution first; supersample only voxels
within one voxel of the surface (use `MeshDistance::closest` to find them).
Interior and exterior voxels are exactly 1 and 0.

**Done when.** Same results as now on `test_surface_stress` (to within
sampling), 8^3 sampling at 2 M voxels, time and memory reported.

## 5. Partial-volume voxels inside the optimizer

**Problem.** The final-part analysis uses partial-volume voxels, but the
optimizer's own model is all-or-nothing at the part boundary. So the stress
constraint (section 11) sees staircase stresses at original CAD surfaces, and
compliance is slightly off there too.

**Approach.** Carry a per-voxel part fill fraction f in `Problem`; modulus
`f * (E_min + rho^p (E0 - E_min))`; volume and its gradient weighted by f;
stress constraint on voxels with f >= 0.5; the CPU reference (`chain_ref.cpp`)
gets the same so the finite-difference tests still apply. With f = 1 everywhere
every existing test must give identical numbers.

**Done when.** Existing tests unchanged with f = 1; `test_surface_stress`-style
check that the optimizer's own stress field at a hole now converges; the
plate-with-hole compliance improves or is unchanged.

## 6. Smaller items

- **App at 1-2 M voxels.** Never run as a full session. The isosurface is
  rebuilt on the UI thread (0.6 s at 2.1 M voxels): move it to the worker
  thread. Check memory with two or three load cases.
- **Thin plates with large in-plane size.** The multigrid hierarchy stops when
  any dimension becomes odd, so a plate 320 x 320 x 2 voxels leaves a
  155 k-DOF coarsest level and the solver refuses it. Needs semi-coarsening
  (coarsen only the directions that still can), which means non-cubic coarse
  elements and a per-level element matrix.
- **PCG iteration counts on thin parts** are 5-10x those of blocky parts
  (120-250 per iteration on the bracket with the stress constraint). A Galerkin
  coarse operator instead of rediscretization is the standard remedy; it costs
  memory (stored coarse stencils).
- **Under-constrained supports** that allow a rotation are not detected; the
  solver just fails to converge. Detect rigid-body modes of the supported node
  set and say which motion is free.
- **Saved projects and face numbers.** Face ids are tied to the mesh; a
  re-exported STEP with a different face order silently points at the wrong
  faces. Store a geometric fingerprint per selected face (centroid, area,
  normal) and re-match or warn on load.
- **Pressure loads** (the prompt lists them as optional): traction along the
  face normal instead of a fixed direction.
- **Published top3d numbers.** The benchmark reference is an independent
  NumPy/SciPy implementation, not `top3d.m`. If MATLAB or Octave is available,
  run `top3d(60,20,4,0.3,3,1.5)` and compare with
  `validation/cantilever_reference.json`.

## Things that look like problems and are not

- `test_gradient` and `test_stress_opt` are slow (2-7 minutes): they do
  hundreds of CPU direct solves for the finite-difference studies.
- The raw voxel stress table and the final-part numbers disagree by 20 % or
  more on parts with holes. That is the staircase error of the raw model
  (THEORY.md 12.1); the final-part numbers are the ones to trust.
- The stress-constraint status can say "met" while the final-part safety factor
  is lower: keep-solid voxels are excluded from the constraint, and the
  constraint uses the raw model.
- Compliance rises during a run while p and beta are increased. Compare
  designs only at equal p and beta.
