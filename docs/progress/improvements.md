# Working through the improvement list

> **Status (2026-11-30):** pushed to
> https://github.com/TrevorPeters0n/topology-optimizer (main). Items #8 and
> #10 are complete (printed-mass estimate, #14 below). #14 makes the program
> shareable. Still open: #3 teardrop holes, #7, #9, the rest of #11 (NEMA 17
> rerun with support-free printing and minimum thickness).

The list is from the full 3D test ([bracket-3d-test.md](bracket-3d-test.md),
section 5), extended by the volume study
([bracket-3d-volume-study.md](bracket-3d-volume-study.md)). This page records
what was done for each item, what was measured, and what is still open.

| # | item | status |
|---|---|---|
| 1 | Goal "lightest part that is strong enough" (safety factor 2) | **done**: setting "required safety factor" (CLI and app). With the stiffness goal the volume fraction is searched (3D bracket: 11.4 g at SF 2.00 in 5 runs); with minimum volume, a stress limit plus correction runs. Not yet the default for new setups (your call) |
| 2 | Stress at feature junctions (fillets) | **re-diagnosed**: the peak was at the held bolt-hole wall, not a junction; safety factor now taken away from supports and loads (THEORY 12.6) |
| 3 | Build orientation suggestion (+ teardrop holes) | orientation **done** (CLI and app reports); teardrop holes open |
| 4 | Export surface quality (terracing, seams) | **done** (2026-11-29): constrained smoothing of flat areas (at most half a voxel) removes the terraces, a smooth union makes a small fillet at feature seams (THEORY 17.23). test_export_quality: plate normals 10.1 -> 1.5 deg RMS, seam roughness 0.60 -> 0.17, volume +0.3 %; members are not shrunk |
| 5 | Bolt-path clearance only where a bolt needs it | **done** (2026-11-29): per hole, `head_side` +-1 clears the bore, the head and tool room on one side and the shank on the other (`head_dia_mm`, `head_clear_mm`, `shank_clear_mm`); 0 keeps the whole axis (default). App: "clear zone" under the hole. THEORY 17.24, test_generate part 5a |
| 6 | Coarse-to-fine speed-up | **done**, with adaptive steps, early tolerance and a 0.1 % plateau: x3.8-4.1 (docs/SPEEDUP_OPTIONS.md) |
| 7 | Re-check the quad perimeter rail | open |
| 8 | FDM material (strength across layers), infill-aware mass | material "PLA (FDM, across layers)" added (yield 25 MPa); infill-aware mass **done** (2026-11-30, see #10) |
| 9 | Thin surface at low volume fractions | **open**: scaling the tolerance with the volume was tried and rejected (below) |
| 10 | Strength that accounts for print orientation and layer lines (stress across layers, interlayer shear, orientation chosen for strength too), and a printed-mass estimate | strength **done** (2026-11-29): material "PLA (FDM, layer-aware)" (50 along / 25 across / 14.4 MPa bond shear; `yield_across_layers_MPa`, `interlayer_shear_MPa`); the final part is checked for all 13 layer orientations; the suggested orientation is the least-support one that reaches the required safety factor (else the strongest), and its factor is the one acted on (warning, JSON, volume search). `topopt_cli check --material` re-checks a part. THEORY 12.7, test_layer_strength. Wall bracket: +X (suggested) 3.63, -Y 7.04, along the layers only 7.77. Printed-mass estimate **done** (2026-11-30): solid within `print_wall_mm` (0.8) of the surface, `print_infill` (15 %) deeper; distance transform plus exact mesh distance near the boundary (THEORY 17.25, test_printed_mass: cube exact, cylinder 0.14 %). Final-part report, `check`, summary.json and the app. Wall bracket (4 mm minimum): 20.9 g solid, about 10.3 g printed; 60 % of its volume is deeper than the walls, so the report notes that the safety factors assume solid material |
| 11 | "Printable without supports" together with the minimum thickness | **fixed, partly** (2026-11-29): the thickness rule now applies to the printed density (filtered again) and switches on at beta = 8 (THEORY 17.22). Wall bracket, 15 %, 3 mm: volume 0.1503 (was 0.233); the rule ends at g = 2.3e-6 against 1e-6 (3.5 % of the surface under 2.5 mm, mostly just above the build plate), shown as a tip in the setup check. Each iteration ~1.6 x the overhang rule alone (both filters run on the CPU). The NEMA 17 mount (8 %) is not rerun yet: 9 s per fine iteration, for the 140 W charger |
| 12 | Voxel-model report with "printable without supports" | **fixed** (2026-11-29): the post-run analysis applied the overhang filter a second time to the printed density. It now analyses the field as given; test_manufacturing part 5 checks the analysis against the optimizer (rel. error 1e-8, limit 1 %) |
| 13 | Volume fraction just above the features' share | **fixed** (2026-11-29): the share check (fill-weighted, as the optimizer counts it) ran only in the app's background check, never in the CLI, and the app could start a run before it finished. It now also runs right before every run (CLI and app), warns above 80 % of the volume fraction, and the coarse stage is skipped when its features take more than 90 % (test_volume_search part D). On the NEMA 17 sample the coarse grid's share is in fact lower (5.30 % vs 5.40 %) |
| 14 | Share the program: runs on other people's PCs | **done** (2026-11-30): `package.ps1 -Zip` builds for RTX 20/30/40/50 (compute 7.5, 8.6, 12.0 + PTX) and writes a portable zip for a GitHub release; app and CLI check the GPU at start-up (no driver / no GPU / driver too old / no code for this GPU) and say what to do instead of failing at the first solve (test_gpu_check; no-GPU case checked with CUDA_VISIBLE_DEVICES=-1). README with the example part's stress and deflection |
| 16 | Buckling: thin compressed members fold before the material breaks (the first printed test bracket folded at about 0.68 x its 10 kg design load, predicted 2.56 x by strength) | **done** (2026-11-30): linear buckling of the final part on finer voxels (4 across the thin members) at two sizes, Richardson-extrapolated; Lanczos on K^-1 K_G with multigrid solves (THEORY 17.28). test_buckling: Euler columns within 0.2-1.6 % extrapolated (square, round from a mesh, a bar turned 30 degrees). The part's safety factor is the lower of strength and buckling (report, summary.json, volume search, app); `topopt_cli buckling`. Test bracket: buckles at 1.30 x; the gap to the test (0.68 x) is open: printed modulus and imperfections to be measured |
| 20 | Generation under 1 minute with the same results (the bar-hook bracket took 19 minutes) | **partly done** (2026-12-14): measured first (Nsight Systems, `TOPOPT_PROFILE=1`): the double-precision operator inside every CG iteration was the largest GPU cost (1/64 rate on this GPU). Now: iterative refinement around a float32 CG with a cancellation-free operator (THEORY 3.7), smoothing steps fused with their residual product, the MMA subproblem solved through its dual for minimum compliance (THEORY 6.5; minimum volume keeps the interior point), and the final-part surface-stress and printed-mass scans in one parallel pass. Bar-hook bracket 1136 s -> 635 s, 3D bracket 194 s -> 120 s, both inside the tolerances fixed beforehand (speed_targets.md). Under 1 minute is not possible for the bar-hook bracket with this method on this GPU: its solver work alone needs more than that at the GPU's measured memory bandwidth (generation-speed.md); for the 3D bracket the floor is lower and faster kernels could still gain |
| 19 | Faster buckling constraint without losing accuracy (runs with buckling took much longer) | **done** (2026-12-01): measured first (`TOPOPT_PROFILE_BUCKLING=1`): 95 % of the buckling time was stiffness solves. The update and adjoint solves now go only to bucklingTol, starting from mu X; Lanczos runs less often when the cheap update agrees with it within 1 % (interval 10 -> 20 -> 40; on the bracket they agreed within 0.4 % every time); a correction rerun takes over the last modes instead of starting with a cold Lanczos. Block solves and guard vectors were tried or ruled out by measurement (THEORY 17.32). Bar-hook bracket, whole lightest-within-limits run: 1751 s -> 1251 s (buckling phase 1514 -> 1023 s), identical result (17.7 g, buckles 2.05x, breaks 2.39x). test_buckling part 7 |
| 18 | Buckling inside the optimizer (the lightest-within-limits test bracket missed its load: the part was shaped for strength and buckling was only patched afterwards) | **done** (2026-12-01): a buckling constraint per load case, switched on at beta 8: p-norm of 1/factor over 3 modes, adjoint sensitivity including the stress dependence of K_G, K_G from x^p without E_min (no void modes); Lanczos every 10th evaluation, one block inverse-iteration step from the last modes in between (13-16 s per iteration on the bracket instead of 109 s). Gradient within 1.2e-4 of central differences (test_buckling part 6). Lightest within limits corrects strength and buckling separately and also loosens both when the part is stronger than needed (test_volume_search part E; THEORY 17.32-17.33). Bar-hook bracket v4: 17.7 g, buckles at 2.05x, breaks at 2.39x (v2 by the search 18.7 g / 2.09x; v3, buckling patched afterwards, 20.0 g / 3.35x) |
| 17 | Say plainly what the limit is and where; orientation and lightest-within-limits with buckling | **done** (2026-12-01): "EXPECTED LIMIT: about L x the loads (F N = m kg)" with what gives way first (buckling / breaking, mode), where (nearest feature, coordinates) and a realistic range, in the CLI, the app ("Expected failure", red / orange markers in the 3D view) and `_print.txt` (THEORY 17.30). The print orientation weighs min(strength, buckling). Minimum volume corrects a buckling shortfall with sqrt(SF / S) on the stress limit, up to 4 passes (THEORY 17.31). Volume fraction of the free space (THEORY 17.29) |
| 15 | Print orientation the user can follow; hooks over bars (test bracket for the layer estimates) | **done** (2026-11-30): any-angle orientation (1650 directions + 26 + flat faces; strength estimated at voxel centres, then checked exactly for the best by support and the strongest), offering 'easiest' (least support reaching the required safety factor) and 'strongest' with the predicted breaking load; build plate drawn in the 3D view; export writes `_print_easiest.stl` / `_print_strongest.stl` rotated onto the plate and `_print.txt` with OrcaSlicer steps (THEORY 17.27, test_layer_strength parts 5-6). New feature `hook`: an open arc around a bar, held only where the bar bears (THEORY 17.26, test_hook). Test part samples/bar_hook_bracket.generate.json (10 kg, safety factor 2). Welcome screen examples: 3D bracket and NEMA 17 mount |

## 1. Lightest part that is strong enough

The program already has this goal: minimum volume with a stress constraint,
validated on the L-bracket (milestone 6). It has never been run together with
the minimum-thickness rule, or on a generated 3D part.

**Experiment 1** (3D bracket, stress limit 25 MPa = 50 MPa / 2, 3 mm minimum
thickness, 1 mm voxels): **diverged.** During the penalty ramp the peak stress
approached the limit (8 -> 24 MPa). When projection and the thickness
constraint switched on (iteration 41, beta = 1), the optimizer kept removing
about 2 % of the volume per iteration while the peak stress ran to 780 MPa.

**Experiment 2** (same, without the minimum-thickness rule): **works.** After
a short overshoot when projection starts (35-41 MPa), the peak tracks the
limit (26-27 MPa) as the volume falls.

So the failure is the thickness constraint combined with minimum volume. It
switches on at the first projection step, while the design is still grey,
and scores every grey member as "too thin". One way to satisfy it is to
delete grey material, which is also what minimum volume wants, so together
they outweigh the stress limit. In the stiffness goal the fixed volume keeps
the material, which is why that combination works.

Planned fix: under minimum volume, switch the thickness constraint on only
once the projection has sharpened the design (beta >= 8).

**Second issue: voxel stress vs final part.** In the 12 % run the voxel
model's peak was 14 MPa, but the exported part's surface peak was 26 MPa.
Voxel-centre stresses sit half a voxel inside the surface (THEORY 8.3, 12).
A limit of 25 MPa in the optimizer can therefore give a final part well
above 25 MPa. Planned: after the run, compare the final part's safety factor
with the target; if it misses, rerun with the limit scaled by the measured
ratio, starting from the previous design. Each correction is reported.

**Experiment 3** (same as experiment 1, with the thickness constraint switched
on only from beta = 8, `OptSettings::lengthBetaStart`, set for minimum volume in
generated parts): **stable.** The peak voxel stress stays at the 25 MPa
limit (21-25 MPa) through every projection step, and the volume settles at
about 2.6 % of the envelope. 400 iterations (the limit; the volume was still
creeping down by ~0.01 % per iteration), 16 min.

| | result |
|---|---|
| part | 15.0 g, one piece, watertight; thickness constraint met (g = 1.00e-6) |
| optimizer's constrained stress (voxel model, keep-solid excluded) | 25.2 MPa, at the limit |
| voxel model, all voxels | 27.9 MPa (SF 1.79) |
| exported part, surface, all of it | 47.4 MPa (SF 1.05) at (2.50, 17.14, 10.90) |
| exported part, outside keep-solid | 31.0 MPa (SF 1.6) |

**Correction (2026-11-28).** The 47.4 MPa is not at a strut junction, as
first written here. (2.50, 17.14, 10.90) lies 2.32 mm from the upper wall
bolt's axis at (y, z) = (15, 10), on the M4 hole wall, which the support
holds rigidly. The same holds for every part of the volume study. That peak
is a singularity of the rigid support. Since THEORY 12.6 the safety factor
is taken away from supports and loads.

So the real gap between optimizer and final part is the 1.24x away from the
supports (31.0 vs 25 MPa), not 1.9x. What remains before this goal can be the
default:

- the correction loop: rerun with the limit scaled by the measured ratio,
  now ~1.2x;
- a check with the default speed-ups (adaptive steps, coarse-to-fine).

**Experiment 4 (2026-11-28)**: the real target configuration (3D bracket,
2 mm minimum on 0.667 mm voxels, coarse-to-fine) with the new setting
`"safety_factor": 2`, which makes the stress limit 50 / 2 = 25 MPa. Two more
problems first:

- On the coarse grid (filter radius 2 voxels) the step to beta = 8 doubled
  the stress. Minimum volume now hands over to the fine grid at beta = 4, and
  its coarse stage runs without the thickness constraint.
- Floating-material removal ran inside the coarse stage and cut pieces
  joined through grey voxels (stress x4000). The coarse stage no longer
  removes floating material.

| | result |
|---|---|
| part | 11.9 g (2.03 % volume), watertight, thickness rule met (0.001 % of the surface under 1.67 mm) |
| optimizer's stress | 25.1 MPa (limit 25) |
| final part, away from supports | 21.5 MPa hanging (SF 2.33), 25.2 MPa skewed (**SF 1.98**: required 2 within 2 %, no correction pass) |
| iterations | 144 coarse + 387 fine (~7 s each on the fine grid: ~45 min of compute) |

It works, but it is **slow and not lighter**: the 2 % part of the volume
study (stiffness goal) weighs the same 11.9 g and has a safety factor of 2.36.
The stress-constrained optimization ended in a worse local optimum at six
times the cost.

Hence the approach for the default goal: search the volume fraction with the
stiffness goal (fast, robust), judged by the final part's safety factor. In
the volume study it rises smoothly with the volume, roughly as volume^0.6.

**Experiment 5: volume search (2026-11-28).** Stiffness goal, required safety
factor 2, 3D bracket (2 mm minimum, fast defaults). Each run is a normal
generated run, judged by its final part (THEORY 13.1):

| run | volume fraction | final-part safety factor | mass |
|---|---:|---:|---:|
| 1 | 12 % | 6.76 | 71 g |
| 2 | 4 % | 3.60 | 23.8 g |
| 3 | 1.58 % | 1.49 (fails) | 9.4 g |
| 4 | 2.16 % | 2.39 | 12.9 g |
| 5 | **1.92 %** | **2.00** | **11.4 g** |

Lighter than the minimum-volume result (11.9 g at SF 1.98), robust, and each
run takes 5-10 min with the speed-ups. The part:

![safety factor 2](img/vfsf2_iso.png)
![safety factor 2, axes](img/vfsf2_axes.png)

STL: [stl/bracket_3d_sf2.stl](stl/bracket_3d_sf2.stl) (local, git-ignored).

Caveats:

- At 1.92 % volume, 2.8 % of the generated surface is under 1.67 mm
  (item #9).
- The safety factor is for solid PLA along the lines (50 MPa). With the
  "PLA (FDM, across layers)" material, the same search would find the part
  for 25 MPa.

## 9. Thin surface at low volume fractions

**Hypothesis.** The thickness constraint g is averaged over all design
voxels, so at 2 % volume it allows six times more thin material per gram
than at 12 %.

**Tried.** Scaling its tolerance with the volume, eps x min(1, volume /
0.12), compared on the 3D bracket at 2 % with the current code. Criteria
fixed beforehand: surface under 1.67 mm <= 0.3 %, compliance <= +5 %, final
safety factor >= 0.95x, one piece.

| | tolerance as before | scaled (eps / 6) |
|---|---:|---:|
| surface under 1.67 mm | 2.12 % | **0.88 %** (criterion 0.3 %: fails) |
| under 2 mm | 7.5 % | 3.7 % |
| final-part compliance (hanging) | 171.5 N mm | 172.9 N mm (+0.8 %) |
| final-part safety factor | 2.14 | **1.96** (x0.92: fails) |

A six times tighter constraint gives only 2.4 times less thin surface, and
costs strength. So the volume share is not the whole story. Not adopted:
the setting `lengthEpsRefVolume` stays available, off.

Next step: find out where the thin surface sits. Candidates:

- members ending at features (the indicator skips feature voxels);
- the export's smoothing;
- members thinner than the filter radius that the indicator scores as
  skeleton-free.

**Where the thin material is** (morphological opening of the voxel design
with a 2 mm ball). At 2 %, 4.8 % of the solid voxels are in members thinner
than 2 mm (0.35 % at 12 %):

- 24 % of them within 1 mm of a boss surface, mostly the hanger. The
  thickness indicator skips feature voxels, so a member's end at a boss is
  not checked.
- 40 % more than 8 mm from any feature: the thin webs between the struts.

Two separate problems, then: member ends at features, and thin sheets. The
second suggests the indicator lets a sheet pass at a smaller thickness than
a strut. Its 1D exactness argument holds for a plate's profile, but the
filtered density of a thin sheet is not the 1D value once the sheet is
narrow. To be measured on a plate test.
