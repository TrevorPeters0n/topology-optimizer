# Remaining work

State: all six milestones of `topopt_fable_prompt.md` are done, plus the
final-part stress analysis (THEORY section 12) and the follow-up items of the
previous version of this file (sections 13-16 and 3.6 of THEORY; results at the
end of `docs/MILESTONES.md`):

| Earlier item | Status |
|---|---|
| 1. Sparse voxel storage | done: 3.5x less GPU memory, 2x faster on the bracket |
| 2. MMA on the GPU | done: same iterates as the CPU class to 3e-11, ~3x faster iterations |
| 3. Lightest part that is strong enough | done: `--min-volume`, app "goal" |
| 4. Fill fractions only where needed | done: 8^3 sampling at any size |
| 5. Partial-volume voxels in the optimizer | done as an option (off by default; see below) |
| 6. App work on the UI thread | surface extraction moved to a worker thread |
| 6. Thin plates | semi-coarsening |
| 6. Under-constrained supports | detected, free motion named |
| 6. Face numbers in saved projects | fingerprints + re-matching |
| 6. Pressure loads | done |

Twenty-two test programs pass (`test.bat`, about 25 minutes).

## Ground rules this project has been run by

- **Validation is not optional and not faked.** Every numerical feature has a
  test that compares against something independent (an exact solution, a CPU
  double-precision reference, finite differences) with a stated tolerance.
- **Tolerances are written down before the first run.** When one fails, find
  out why before touching it. If it has to change, the test file records the
  old value, the measurement and the reason (see the headers of
  `test_gradient.cpp`, `test_isosurface.cpp`, `test_surface_stress.cpp`,
  `test_partial_volume.cpp`).
- **Say what was not checked.** In particular the GUI: mouse interaction cannot
  be driven from a session. Use the scripted mode (`topopt_app --project ...
  --run --screenshot out.ppm`, see BUILDING.md), convert the PPM with PIL in
  `validation\\.venv`, and look at the image.
- Units are mm, N, MPa everywhere, shown in every field and report.
- One local commit per finished piece; nothing is pushed anywhere.
- Build with `build.bat`, test with `test.bat`. The laptop sleeps when idle:
  wall-clock totals of long runs are unreliable, use per-iteration medians
  (`validation/summarize_history.py`).
- Results of non-convex runs move with any change of floating-point summation
  order (GPU MMA, sparse storage): compare to printed digits over the first
  iterations, and treat later differences of ~0.1 % in compliance and a few
  iterations as noise. MILESTONES.md documents how large they are.

## What is left

1. **PCG iteration counts on thin parts** are still 5-10x those of blocky
   parts (50-60 per solve on the bracket at 0.25-0.5 mm, more with the stress
   constraint). A Galerkin coarse operator (stored 81-entry block stencils per
   coarse node) or line smoothing along the thin direction are the standard
   remedies. Done when the bracket's PCG count halves with all tests passing.
2. **Minimum volume with a stress limit** needs a small move limit (0.05, see
   MILESTONES); it converges in 200-300 iterations. If speed matters, a
   move-limit continuation (start 0.2 while the stress is well below the limit)
   could be tried, judged on the L-bracket of `test_min_volume`.
3. **Partial-volume voxels in the optimizer** are validated (gradients, the
   plate with a hole) but off by default because they change results and cost
   ~40 % more time on the bracket at 1 mm for little gain there. Worth turning
   on by default only after a case where the critical stress is at an original
   hole or fillet shows a clear benefit in the final-part safety factor.
4. **Memory**: the remaining per-node cost (~220 B with two load cases) and
   the GPU MMA (136 B per design voxel with m = 1) dominate. Storing the load
   vectors sparsely and running the MMA vectors in a mix of float and double
   would roughly halve it; only worth doing if 4 GB cards are the target.
5. **Published top3d numbers.** The benchmark reference is an independent
   NumPy/SciPy implementation, not `top3d.m`. If MATLAB or Octave becomes
   available, run `top3d(60,20,4,0.3,3,1.5)` and compare with
   `validation/cantilever_reference.json`. (Installing Octave is the user's
   decision.)
6. **Saved sample project**: `samples/l_bracket.topopt.json` predates face
   fingerprints. Running `make_samples` regenerates it with them (and rewrites
   the STEP/STL, which should come out identical).

## Things that look like problems and are not

- `test_gradient`, `test_stress_opt`, `test_min_volume` and
  `test_partial_volume` are slow (2-7 minutes): hundreds of CPU direct solves
  for the finite-difference studies, and full optimizations.
- The raw voxel stress table and the final-part numbers disagree by 20 % or
  more on parts with holes. That is the staircase error of the raw model
  (THEORY 12.1); the final-part numbers are the ones to trust.
- The stress-constraint status can say "met" while the final-part safety factor
  is lower: keep-solid voxels are excluded from the constraint, and the
  constraint uses the voxel model.
- Compliance rises during a run while p and beta are increased. Compare
  designs only at equal p and beta.
- A minimum-compliance run can end heavier than the minimum-volume run with the
  same compliance limit (`test_min_volume` b): SIMP is non-convex, both are
  local optima.
- The free-motion warning treats voxels that touch only along an edge as
  separate pieces (they are hinged): such a piece reports all six motions even
  if the hinge holds its translations.
