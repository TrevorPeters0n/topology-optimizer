# Milestone reports

Hardware for all numbers: NVIDIA GeForce RTX 3050 6GB Laptop GPU (driver 610.88),
Windows 11, MSVC 19.44, CUDA 13.5. Units: mm, N, MPa.

All six test programs pass (`cd build && ctest`). Each prints value, reference,
error and tolerance; the numbers below are copied from those logs.

---

## Milestone 1 — voxel grid, hex element, matrix-free MG-PCG solver

### What works

- Structured voxel grid; 8-node hex with one precomputed 24×24 `KE0`.
- Matrix-free operator on the GPU (no global matrix), per-axis Dirichlet
  supports, zero-stiffness "outside" voxels removed from the system.
- Geometric multigrid V-cycle (Chebyshev/Jacobi smoothing with a rigorous
  eigenvalue bound, trilinear transfer, rediscretized coarse levels, CPU sparse
  Cholesky on the coarsest level) as preconditioner for CG.
- Mixed precision: CG in double, multigrid in float32.
- CPU double reference (Eigen assembled matrix + Cholesky) for validation.

### Test results

| Test | Result | Tolerance |
|------|--------|-----------|
| Element: rigid-body modes → zero force (ν = 0, 0.3, 0.45) | ≤ 5.0e-16 | 1e-12 |
| Element: constant-strain energy exact | ≤ 6.4e-16 | 1e-12 |
| Mesh patch (uniaxial tension, rollers), CPU double | 2.1e-15 | 1e-9 |
| Mesh patch, GPU | 9.8e-9 | 1e-4 |
| GPU vs direct solve, random density (contrast ~125), rel. L2 | 3.8e-9, 1.7e-9 | 1e-4 |
| GPU vs direct solve, L-shaped part with outside voxels | 7.6e-10, 5.7e-10 | 1e-4 |
| GPU vs direct solve, solid frame in 1e-9 void: compliance | 2.5e-11, 1.5e-10 | 1e-3 |
| … same, displacement on solid nodes | 1.7e-8, 5.5e-9 | 1e-3 |

(two values = 16×8×8 and 32×16×16 grids; PCG rtol 1e-6)

Cantilever 80 × 10 × 10 mm, E = 2000 MPa, tip shear 10 N, against Timoshenko
(ν = 0, reference 1.033600 mm):

| elements through thickness | h [mm] | elements | DOFs | tip deflection [mm] | error | PCG its | solve [s] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2  | 5.0    | 64      | 459     | 0.917333 | −11.25 % | 2 | 0.003 |
| 4  | 2.5    | 512     | 2 475   | 1.001776 | −3.08 %  | 7 | 0.006 |
| 8  | 1.25   | 4 096   | 15 795  | 1.025459 | −0.79 %  | 7 | 0.009 |
| 16 | 0.625  | 32 768  | 111 843 | 1.031565 | −0.20 %  | 7 | 0.018 |
| 32 | 0.3125 | 262 144 | 839 619 | 1.033105 | −0.05 %  | 8 | 0.105 |

Error falls by ~4× per halving of `h` (second order). Criteria were ≤ 2 % at 16
elements and monotone decrease: both met. The mesh is too stiff when coarse
(shear locking of the trilinear element): **members need about 4 voxels across
to be within ~3 % in bending, 8 for under 1 %.** With ν = 0.3 the fully clamped
end restrains Poisson contraction, which beam theory ignores; the FE result
converges to −0.9 % of Timoshenko there. That case is reported, not asserted.

### The float32 failure

The first implementation followed the prompt (float32 vectors, double dot
products) and failed: at 32 elements through the thickness the deflection was
off by +21.8 % although CG reported convergence. Cause and fix (mixed
precision) are derived in THEORY.md §3.5. A full-double build gives the same
numbers as the mixed build to all printed digits.

### Solver timing and memory (single cold-start solve, rtol 1e-5)

| Grid | Voxels | DOFs | Levels | PCG its | Solve [s] | per iteration | GPU buffers |
|------|-------:|-----:|-------:|--------:|----------:|--------------:|------------:|
| 160 × 80 × 80   | 1.02 M | 3.17 M  | 5 | 9 | 0.33 | 36 ms  | 140 MB |
| 208 × 104 × 104 | 2.25 M | 6.91 M  | 4 | 9 | 0.93 | 104 ms | 304 MB |
| 256 × 128 × 128 | 4.19 M | 12.83 M | 7 | 9 | 1.12 | 125 ms | 565 MB |

Iteration count is independent of mesh size for uniform material. The middle
row is slower per iteration and has a 5.7 s setup (others 0.12 s) because its
dimensions only allow 4 levels, leaving a 15k-DOF coarsest problem for the CPU.
**Grid dimensions should be multiples of 16 or 32**; the voxelizer in milestone
3 will pad to that automatically.

### Limitations

- Convergence degrades with stiffness contrast: ~9 iterations for uniform
  material, 30–50 for near-0/1 designs (see milestone 2 runs). That is the
  price of rediscretized coarse levels at a contrast of 10⁹; it was acceptable
  in every run so far.
- The coarsest solve and the factorization run on the CPU.
- Only homogeneous Dirichlet conditions (fixed = 0); no prescribed displacement.
- The patch test is the regular-mesh version (a voxel grid has no distorted elements).

---

## Milestone 2 — filter, projection, OC/MMA, load cases, benchmarks, CLI

### What works

- Density filter (cone weights, radius in mm), smoothed Heaviside projection,
  SIMP, with sensitivities through the exact transpose chain, on the GPU.
- OC (GPU bisection) and MMA (Svanberg; CPU, multithreaded), continuation on
  `p` and `β`, three stopping criteria.
- Multiple weighted load cases, each with its own supports and loads.
- Keep-solid, keep-void and outside regions.
- Headless CLI (`topopt_cli`): built-in benchmarks, JSON project files,
  density/history/summary output, per-run GPU memory report.
- Material library (PLA, PETG, ABS, standard resin, tough resin, 6061-T6);
  values are typical handbook numbers to be edited against your own tests.
- `InitialDensitySource` interface for an external warm start (nothing else).

### Test results

Sensitivities (12×8×8 L-shaped part with solid, void and outside voxels, two
load cases with different supports):

| Check | p=3, β=0 | p=3, β=4 | p=1, β=16 | Tolerance |
|-------|---------:|---------:|----------:|----------:|
| CPU analytic vs central FD, best step (compliance) | 1.8e-8 | 1.3e-7 | 1.8e-6 | 1e-5 |
| CPU analytic vs central FD, best step (volume)     | 1.3e-11 | 6.1e-10 | 6.2e-9 | 1e-5 |
| GPU vs CPU compliance gradient, rel. L2 | 5.2e-8 | 1.1e-7 | 1.7e-7 | 1e-3 |
| GPU vs CPU objective                    | 1.0e-8 | 3.5e-8 | 6.8e-11 | 1e-4 |

FD error vs step for p=3, β=0: 1.6e-6 (h=1e-2), 1.8e-8 (1e-3), 1.7e-7 (1e-4),
5.7e-6 (1e-5), 3.5e-5 (1e-6): second-order decrease, then round-off growth.
The first version of this test used only h = 1e-6 and failed its tolerance for
that reason; the tolerance was not changed.

MMA: Svanberg's 3-variable toy problem satisfies the KKT conditions to 6e-12
with both constraints active; a 2000-variable separable problem matches its
closed-form optimum to 8e-7.

Benchmarks, 60×4×20 voxels, volume fraction 0.3, p = 3, r_min = 1.5, OC,
against `validation/top3d_port.py`:

| Check | Cantilever | MBB | Tolerance |
|-------|-----------:|----:|----------:|
| Iteration-1 compliance | 1.3e-7 | 1.3e-7 | 1e-4 |
| Compliance history, iterations 1–10 | 4.8e-7 | 3.6e-7 | 1e-3 |
| Final compliance | 1.9e-4 (2417.26 vs 2417.71) | 1.0e-7 (2406.5597 vs 2406.5599) | 2 % |
| Mean abs. density difference | 0.013 | 2.4e-6 | 0.05 |
| Iterations | 145 vs 148 | 200 vs 200 | reported |

The cantilever's stopping test (max change < 0.01) hovers at the threshold for
the last ~50 iterations, so a 3-iteration difference and slightly different
gray regions are expected. Side-by-side images: `validation/render_density.py`.

**What "the reference" is.** It is my own NumPy/SciPy implementation of the
algorithm published as top3d (assembled matrix, double, sparse direct solve),
not the original `top3d.m`, and no compliance value is quoted from the paper:
I could not verify one from memory and would not invent one. What is
established: two independent implementations of the same published algorithm
agree to 6–7 digits step by step. What is not: a comparison against numbers
printed in Liu & Tovar (2014). If you have MATLAB/Octave, running
`top3d(60,20,4,0.3,3,1.5)` and comparing with `validation/cantilever_reference.json`
would close that gap; the load is on the bottom edge of the free end as in the
paper's default.

A finding from that comparison: with my own (unit-independent) bracket for the
OC multiplier the early history differed from the reference by 2.6e-3. The
reference's bisection stops at a relative bracket width of 1e-3, so its result
depends on the starting bracket. Reproducing its bracket removed the
difference (table above). Outside the top3d-compatibility settings the
bisection tolerance is 1e-5.

Other checks: MMA on the same problem ends 1.8 % below the reference compliance
(tolerance 5 %; different optimizers find different local optima). Default
settings (MMA with continuation) converge in 188 iterations to a design with
grayness 0.01 % and compliance 1680, 30 % below the gray reference design.

### Optimization run times

Default settings (continuation p 1→3 then β 1→32, filter radius 1.5 mm) unless
noted. "Compute time" is median iteration time × iterations.

| Problem | Voxels | Load cases | Optimizer | Iterations | Stop reason | Median per iteration | Compute time | GPU buffers | Final grayness |
|---------|-------:|-----------:|-----------|-----------:|-------------|---------------------:|-------------:|------------:|---------------:|
| Cantilever 60×4×20 | 4.8 k | 1 | MMA | 190 | objective plateau | 0.15 s | 0.5 min | 1.3 MB | 0.01 % |
| Cantilever 160×40×80 | 512 k | 1 | MMA, single-threaded | 171 | objective plateau | 2.9 s | 8.4 min | 111 MB | 0.02 % |
| Cantilever 256×64×128 | 2.10 M | 1 | MMA | 170 | change < tol | 4.5 s | 12.7 min | 449 MB | 0.02 % |
| `bench/cantilever_pla.json` | 512 k | 2 | MMA | 187 | objective plateau | 1.75 s | 5.5 min | 136 MB | 0.60 % |
| `bench/cantilever_pla.json` | 512 k | 2 | OC | 300 | iteration cap | 1.4 s | 7.0 min | 136 MB | 0.66 % |

Why median × iterations and not the wall-clock total the CLI prints: the laptop
dozed while unattended. One iteration of the PLA/MMA run is recorded at 1108 s
(wall clock 1448 s for 328 s of work), and 22 iterations of the 2.1 M run took
more than three times the median (up to 32 s; wall clock 1160 s), partly
because I ran other jobs alongside. `validation/summarize_history.py` prints
these statistics from any `history.csv`. The 512k single-load-case run had no
such outliers (wall clock 482 s).

Multithreading MMA afterwards cut the 512k iteration from 2.6 s to 1.05 s in a
12-iteration rerun with identical objective values; the 512k row above predates
that and has not been rerun in full.

PCG iterations per solve (min / median / max): 512k cantilever 2 / 18 / 44,
2.1 M cantilever 2 / 23 / 43, PLA project 16 / 35 / 51. They start at ~7 for
the uniform design, peak mid-run while the design is changing and contrast is
rising, and drop to single digits once the design settles and the warm start
is good.

Result images (`validation/render_density.py`): the 512k and 2.1 M cantilevers
give the same layout, two flanges joined by thin shear-web walls; the
two-load-case PLA part becomes a closed box section. Note for later
milestones: closed hollow sections cannot be drained (resin) or need internal
support (FDM); nothing in the optimizer knows that yet.

### Known limitations

- **OC with projection does not settle** (see the OC row above and THEORY.md
  §6.4). Use MMA (the default) whenever `beta_max > 0`.
- MMA runs on the CPU and is now the largest part of an iteration at 0.5–2 M
  voxels. Moving it to the GPU is straightforward for one or two constraints.
- The plateau criterion can stop a run a few iterations after `β` reaches its
  final value if the objective is already flat; tighten `tol_objective` if a
  run looks cut short.
- Geometry is still box-shaped regions from the JSON file; imported geometry,
  voxelization and face selection are milestones 3–4.
- No stress evaluation yet (milestone 5). Compliance-optimal designs can have
  stress concentrations.
- Minimum member size is controlled only through `r_min`; given the element's
  shear locking (milestone 1), `r_min` should be at least ~2 voxels for the FE
  result to be trustworthy in thin members.

---

## Milestone 3 — STL/STEP import, voxelization, 3D viewer

### What works

- **STL import**, ASCII and binary (detected from the file), vertices welded,
  normals from vertex order (the file's normals are ignored), inside-out meshes
  flipped, open-edge count reported.
- **STEP import** through OpenCASCADE 8.0.1: every B-rep face is tessellated
  and its triangles carry the face index (the basis for face selection in
  milestone 4); the file's length unit is converted to mm.
- **Voxelizer**: signed ray crossings along x, y and z with a 2-of-3 vote
  (THEORY.md section 7), grid padded for multigrid, part centred in the grid.
- **Viewer** (`topopt_app`): load by path or file dialog; shaded part with
  bounding box and axes; orbit, pan, zoom, preset views; mesh statistics with a
  watertightness indicator; material picker with units; voxel-size input with
  live grid dimensions, voxel count and GPU-memory estimate before running; a
  warning when the thinnest dimension has fewer than 4 voxels; voxelize and
  preview the voxel model.
- CLI: `topopt_cli voxelize <file> --h <mm>`.
- `make_samples` writes an L-bracket with bolt holes as STEP and STL.

### Test results

| Test | Result | Tolerance |
|------|--------|-----------|
| Box 20×10×5 mm, h = 0.5: voxel volume, voxel-by-voxel classification | exact | 1e-12 |
| Sphere R = 10: voxel vs mesh volume at h = 1 / 0.5 / 0.25 mm | 1.06 % / 0.34 % / 0.08 % | 1 % at 0.5, 0.5 % at 0.25 |
| Leaky sphere (3 triangles removed, 9 open edges), inside-voxel count vs intact | identical (138 voxels decided by vote) | 0.5 % |
| Two overlapping box shells: voxel volume vs union | exact | 1e-12 |
| STL binary / ASCII / inside-out round trip: counts, closed surface, volume | 1e-9 | 1e-6 |
| Thin plate 80×60×3 mm: coarsest multigrid level | 2016 DOFs | 20 000 |
| STEP block with hole: faces | 7, all tagged | 7 |
| STEP: watertight after welding | 0 open edges | 0 |
| STEP written in mm and in inches: size and position in mm | ≤ 4e-11 mm | 1e-6 mm |
| STEP volume vs exact, deflection 0.05 / 0.005 mm | 3.4e-4 / 7.6e-5 | 3e-3 / 5e-4 |
| STEP → voxels at h = 0.5 mm, volume vs exact | 3.2e-3 | 1e-2 |
| L-shape from two shells → voxels → GPU solve vs direct solve (h = 2.5 mm) | 1.4e-11 | 1e-6 |
| … deflection h = 2.5 → 1.25 mm | 4.5 % change | 10 % |

The L-shape deflection converges 0.2368 → 0.2480 → 0.2527 mm at h = 2.5,
1.25, 0.5 mm (1.9 % between the last two). The sample bracket voxelizes with
−0.04 % volume error at 0.5 mm.

### Timings

| Operation | Time |
|-----------|-----:|
| Load `l_bracket.step` (17 faces, 544 triangles) | 0.04 s |
| Voxelize bracket at 0.5 mm (1.15 M-voxel grid) | 0.013 s |
| Voxelize bracket at 0.25 mm (9.2 M-voxel grid) | 0.07 s |
| GPU solve, L-shape at 0.5 mm (320 k part voxels in a 1.15 M grid), rtol 1e-8 | 0.56 s, 27 PCG its |

### How the viewer was checked

By me, through the screenshot mode: the STEP bracket and the voxelized STL
bracket render correctly with the panel contents shown. **Not checked: mouse
orbit/pan/zoom and the file dialog**, which need a person at the window.
The preset-view buttons use the same camera code as the screenshots.

### Changes to earlier milestones

- Multigrid may now coarsen down to a single voxel of thickness, so thin
  plates do not end with a huge coarsest problem. Milestone 1–2 tests rerun.
- Grid padding picks the smallest power-of-two multiple that leaves a coarsest
  level of ≤ 3000 DOFs, instead of always the largest: padding to 32 inflated
  the bracket grid by 64 %.

### Known limitations

- **Bounding-box grid.** Memory and matrix-free work scale with the box, not
  the part: the bracket fills 17 % of its grid (195 k of 1.15 M voxels at
  0.5 mm). Outside voxels cost memory and kernel time but no unknowns. A sparse
  grid would fix this and is a substantial change to the solver.
- The 3-direction vote copes with small gaps, not with large missing patches or
  gaps that line up along two axes.
- STEP files with several solids are treated as one surface; faces shared
  between touching solids would be counted twice. Assemblies are not handled.
- The voxel preview draws every boundary face; fine up to a few million
  voxels, not optimised beyond that.
- The STEP tessellation tolerance is fixed at 0.05 mm in the app.
- Face picking, supports and loads are milestone 4; the viewer cannot run the
  optimizer yet.

---

## Milestone 4 — face selection, supports and loads, load cases, keep regions, live run

### What works

- **Faces.** STEP uses its B-rep faces. STL triangles are grouped into faces by
  region growing over neighbouring triangles whose normals differ by less than
  a user-set angle (default 30°).
- **Picking.** Click selects the face under the cursor, Ctrl+click adds or
  removes, clicking empty space clears. Selected faces are yellow.
- **Assignments** on the selection, for the active load case: fixed support
  (any of X, Y, Z), force (vector, or a magnitude pushing/pulling along the
  face normal; the total is spread over the selected faces), keep-solid and
  keep-void regions of a given depth behind the faces. Supports and forces can
  add a keep-solid region in the same click. Supported faces are blue with
  pins, loaded faces red with an arrow, keep-solid green, keep-void purple.
- **Load cases**: add, rename, weight, enable/disable, remove.
- **Run** on a worker thread with pause, resume and stop; the density preview
  (voxels above an adjustable threshold) refreshes every N iterations; plots
  of compliance and volume fraction; iteration read-out with PCG count and GPU
  buffer size; readable error messages (for example a load case with no
  support).
- **Project file** (`*.topopt.json`): geometry path, face angle, voxel size,
  material, load cases, assignments and optimizer settings; save/open in the
  app, `topopt_cli run-setup` headless.
- Material values are editable in the app.

### How selections reach the voxel model (`src/core/setup.cpp`)

Every boundary face of the voxel model (a square between an inside and an
outside voxel) is tagged with the mesh face it lies on: among the triangles
about as close as the nearest one, the one facing the same way as the square.
A support fixes the nodes of the squares tagged with the selected faces. A
force is a uniform traction over those squares: each square has area h² and
gives a quarter to each corner, scaled so the total is exactly the requested
force. A keep region is every part voxel whose centre lies within the given
depth of the selected faces.

### Test results (`test_setup`)

| Check | Result | Tolerance |
|-------|--------|-----------|
| Face grouping: box / sample bracket STL | 6 / 11 faces | 6 / 11 |
| Ray pick onto the bracket base: hit distance, face | 94 mm exact, base top face | 1e-9 |
| Box: support on a face fixes exactly that plane's nodes | 231 of 231 | exact |
| Box: 100 N on a face, sum and tributary distribution | exact | 1e-12 |
| Bracket hole selected through its cylindrical face: farthest support node from the cylinder | 0.61 mm at h = 1 mm | 1 voxel |
| Keep-solid ring 2 mm around a 6 mm hole: volume vs annulus | −4.5 % | 15 % |
| Force on a hole face: applied total | exact | 1e-12 |
| Load case without supports | rejected with a message | rejected |
| Project file round trip | identical | identical |
| Optimization from selections (bracket, 1 mm voxels, 40 %): stop reason | objective plateau, 174 iterations | not the cap |
| … volume fraction | 0.4000 | 1e-3 |
| … keep-solid voxels exactly 1, outside exactly 0 | yes (936 solid) | exact |
| … grayness | 0.08 % | 5 % |

All ten test programs pass.

### How the app was checked

Through its scripted mode, looking at the screenshots:

- project loaded: colours, pins, force arrow and the item list are right;
- three scripted clicks (one plain, two with Ctrl) through the real picking
  code select exactly the three faces under those pixels;
- run at iteration 60: live preview with keep-solid rings, plots, read-out;
- run to completion: "Finished: objective plateau", 172 iterations, same
  result as `topopt_cli run-setup` on the same file (compliance 1092.1 N·mm).

**Not checked by me:** real mouse clicks (the scripted clicks share the code
from the pixel position onwards, not the mouse-event handling), the Pause /
Resume / Stop buttons, Save/Open project through the dialogs, and removing
items or load cases through the UI.

### Timings (sample bracket, 1 mm voxels, 143 k-voxel grid, 24 k part voxels)

| Run | Iterations | Per iteration | GPU buffers |
|-----|-----------:|--------------:|------------:|
| 1 load case (test) | 174 | 0.24 s | 38 MB |
| 2 load cases (sample project) | 172 | 0.35 s | 38 MB |

PCG needs 50–130 iterations per solve late in these runs, noticeably more
than the block benchmarks (20–50): thin plates a few voxels thick with 10⁹
contrast are the hard case for this multigrid.

### Known limitations

- **Preview is blocky**: voxels above a threshold, not a smooth isosurface.
  Marching cubes comes with export in milestone 5 and will replace it.
- **Face ids are tied to the mesh.** For STL they depend on the grouping
  angle; changing it removes existing assignments. If a STEP file is
  re-exported with a different face order, saved projects point at the wrong
  faces. Nothing detects that yet.
- **Forces on inclined or curved faces** are spread over the staircase voxel
  faces, which have more area than the true face; the total force is exact,
  the local distribution is not.
- **No pressure loads, no moments, no prescribed displacements.**
- A load case is rejected if x, y or z is not fixed anywhere, but supports
  that still allow a rotation are not detected; the solver then fails to
  converge rather than explaining why.
- Picking tests every triangle (fine for meshes up to a few hundred thousand
  triangles).
- The STL face grouping can merge faces across fillets (everything joined by
  small angle steps becomes one face); lower the angle to split them.

---

## Milestone 5 — stress check, result views, export, verification, project files

### What works

- **Stress check** after every optimization (app and CLI): von Mises stress at
  voxel centres per load case; maximum, 99.9th percentile, safety factor
  against the yield strength, largest displacement; a clear warning when the
  safety factor is below a user threshold (default 2). Material volume and
  mass (library densities; editable).
- **Result views** in the app: density, von Mises stress, displacement
  magnitude or safety factor, per load case, on the smooth result surface,
  with a colour legend and an adjustable stress scale.
- **Export**: isosurface of the filtered density at 0.5 (marching tetrahedra),
  Taubin smoothing (default 10 passes), binary STL, checked watertight.
- **Verification**: the exported mesh is re-voxelized on the same grid and
  every load case re-analysed; the report gives the change in compliance,
  maximum and 99.9th-percentile stress, and mass against the optimized field.
- **Project files**: `name.topopt.json` (geometry path relative to the file,
  face angle, voxel size, material, load cases, assignments, settings) plus
  `name.topopt.json.result.bin` (physical and filtered density, final p and
  beta). Opening restores the result without re-running the optimization.
- The live preview is an isosurface instead of blocks (chamfered while the
  run is in progress, smooth once the final filtered density is available).

### Test results

Isosurface (`test_isosurface`, CPU):

| Check | Result | Tolerance |
|-------|--------|-----------|
| Sphere, 3-voxel density ramp: closed manifold, outward | yes | required |
| … volume vs exact sphere | 0.13 % | 1 % |
| … area vs exact sphere | 0.06 % | 2 % |
| … radius scatter, no smoothing | 0.0017 mm | 0.01 mm (set after measuring) |
| Binary box: closed, volume | 0.22 % | 3 % |
| Voxels touching only along an edge / at a corner | closed | closed |
| Taubin ×20 on the box: volume change | +0.13 % | 1.5 % |
| Laplacian ×20 for comparison | −3.2 % (shrinks more) | ordering |
| Binary sphere smoothed, re-voxelized: inside count | identical | 2 % |

Two expectations in this test were wrong on the first run and were revised
with the reason recorded in the test file: surface area on a *one-voxel* ramp
(+4.7 % against a 2 % tolerance) and "20 Taubin passes halve the staircase of
a binary sphere" (measured: −37 %). The diagnostic `tests/diag_isosurface.cpp`
showed both are properties of near-binary input, not of the extraction: with a
ramp of 2 voxels or more the surface is essentially exact (THEORY.md 9.2). The
area tolerance now applies to the representative 3-voxel ramp; the
radius-scatter limit was chosen after seeing the numbers and says so.

Stress, export and verification (`test_stress`, GPU):

| Check | Result | Tolerance |
|-------|--------|-----------|
| Uniaxial tension, 10 MPa: von Mises in every voxel | exact | 1e-6 |
| Cantilever, 16 voxels thick, outer rows vs beam theory (bending) | 0.19 % | 2 % |
| … rows at the neutral axis (shear) | 0.19 % | 3 % |
| Compliance / P vs milestone-1 tip deflection | 3e-7 | 1e-5 |
| Safety factor = yield / max stress | exact | 1e-12 |
| Optimized 48×16×24 cantilever, exported: watertight | 0 open edges | 0 |
| … mass, mesh vs field | −2.6 % | 3 % |
| … compliance, mesh vs field | −0.07 % | 10 % |
| … max von Mises, mesh vs field | 0.00 % | reported |

All twelve test programs pass.

### Sample bracket end to end (1 mm voxels, PLA, two load cases)

| | pull +x (200 N) | side +y (100 N) |
|---|---:|---:|
| Compliance | 1021.7 N·mm | 140.9 N·mm |
| Max von Mises | 41.0 MPa | 21.7 MPa |
| 99.9th percentile | 39.3 MPa | 19.6 MPa |
| Safety factor (yield 50 MPa) | **1.22** | 2.31 |
| Largest displacement | 6.84 mm | 1.69 mm |

The tool warns that 1.22 is below the limit of 2: a 6 mm PLA bracket at 40 %
material is too light for a 200 N pull. Material 9706 mm³, 12 g. Export:
80 728 triangles, watertight, 0.9 s including verification; verification
against the field: compliance −0.02 % / −0.03 %, max stress −0.02 % / +0.06 %,
volume −3.7 %. Reopening the saved project reproduces the same table.

The volume difference (−2.6 % and −3.7 % in the two cases) is systematic: the
field's "material volume" counts partial densities and the full voxel volume
at the part boundary, while the isosurface cuts corners where the field is a
step. Mass from the exported mesh is the better number for the printed part.

### How the app was checked

Scripted runs with screenshots: stress view after a full run; safety-factor
view with legend plus the export and verification read-out; project saved,
closed and reopened in a new process, showing the restored result in the
displacement view with identical numbers. **Not checked by me:** the view
combo boxes, the stress-scale field, the smoothing-passes field and the
Export / Save buttons as mouse actions (the script calls the same functions),
and a full app session at 1–2 M voxels (only the surface extraction was timed
at that size).

### Known limitations

- **Peak stress is mesh-dependent** at singular points and staircase surfaces
  (THEORY.md 8.3); the safety factor uses the maximum and is therefore
  conservative, sometimes very. Voxel-centre values under-read surface peaks
  by half a voxel.
- **The verification uses the same voxel size** as the optimization, so it
  checks that export preserved the design, not that the mesh is fine enough.
- **Part boundaries and keep-solid edges are chamfered staircases** in the
  export: the original CAD surface is not re-used there.
- The isosurface is rebuilt on the UI thread at every preview. Measured with
  `topopt_cli isosurface`: 0.03 s for the bracket (143 k-voxel grid), 0.17 s at
  512 k voxels, 0.60 s at 2.1 M voxels (1.29 M triangles), plus 0.84 s for the
  10 smoothing passes on the final surface. At 2 M voxels the window therefore
  freezes for about half a second at each preview; raise "preview every N".
- Isotropic strength: FDM layer adhesion is not modelled. Enter the weaker
  (across-layer) strength as the yield strength to stay on the safe side.
- Closed internal cavities are exported as they are (an inner shell in the
  STL); nothing checks for trapped resin or unsupported interior.
- Result files are not checked against the geometry they were made for beyond
  the grid dimensions.

---

## Milestone 6 — stress-constrained optimization

### What works

- **Stress constraint during optimization** (MMA): relaxed stress
  `σ = ρ^q · solid von Mises` (q = 0.5), p-norm aggregation (P = 8) with
  adaptive normalization, one constraint per enabled load case, adjoint
  sensitivities with one extra GPU solve per load case, chained through the
  projection and the filter.
- **Attainability check**: before optimizing, the fully solid part is analysed
  and the run says if the limit is below what any design could reach.
- **Status at the end**: "stress limit met / NOT met" with the peak in the
  constrained voxels.
- CLI `--stress-limit <MPa>`, `bench lbracket`; app checkbox and limit field;
  stored in project files.

### Test results (`test_stress_opt`)

Gradient of the stress p-norm (12×8×8 L-shaped part with outside, keep-solid
and keep-void voxels, two load cases):

| Check | p=3, β=0 | p=3, β=4 | Tolerance |
|-------|---------:|---------:|----------:|
| CPU adjoint vs central FD, best step, case A | 2.8e-7 | 6.7e-7 | 1e-5 |
| … case B | 5.6e-7 | 2.5e-7 | 1e-5 |
| GPU vs CPU p-norm | 2.8e-9, 3.1e-8 | 1.4e-10, 3.3e-8 | 1e-5 |
| GPU vs CPU gradient, rel. L2 | 1.2e-7, 7.9e-8 | 3.0e-7, 1.4e-7 | 1e-3 |

FD error vs step (case A, β = 0): 2.0e-5, 2.8e-7, 8.9e-7, 7.4e-6, 5.2e-5 for
h = 1e-2 … 1e-6. One criterion was revised: "error falls ≥ 30× from h = 1e-2 to
1e-3" failed for one of the four cases (6.4e-6 → 5.6e-7, 11×) because the error
at 1e-3 was already at the round-off floor; the check now also accepts an
error below 1e-6 there. The 1e-5 best-step tolerance is unchanged.

L-bracket benchmark (96×8×96 voxels, leg width 38, 60 N, volume fraction 0.4,
r_min 2.5 voxels; clamped end and load pad keep-solid and excluded):

| | Compliance only | Stress limit = 0.7 × that peak | Criterion |
|---|---:|---:|---|
| Iterations, stop reason | 182, objective plateau | 219, objective plateau | not the cap |
| Peak von Mises (non-pad voxels, ρ ≥ 0.5) | 7.006 MPa | 4.904 MPa | ≤ 1.15 × limit (4.904) |
| Compliance | 47.21 N·mm | 49.80 N·mm (+5.5 %) | ≤ +25 % |
| Volume fraction | 0.4000 | 0.4000 | ≤ 0.401 |
| Run time | 32 s | 59 s | — |

A 30 % lower peak stress costs 5.5 % stiffness. The designs differ where
expected (`validation/render_corner.py`): without the constraint the upper
member of the horizontal leg runs straight into the sharp inner corner; with
it, the member drops away from the corner and joins through a sloped fillet.

**What this validates and what it does not.** The gradient is verified, and
the optimizer demonstrably holds the peak stress at the limit and reshapes the
re-entrant corner in the way the literature describes for this benchmark. I
have not compared against a published number: the usual L-bracket results are
2D, minimise mass rather than compliance, and depend on mesh, P and q, so
there is no single reference value I could quote honestly. The comparison is
qualitative plus the self-consistency checks above.

### Two things found while testing

1. **Limit cycle.** With the textbook normalization update the run sat at the
   limit from iteration ~200 but cycled with period 5 (compliance ±0.05 %,
   stress ±0.07 %) and ran to the 500-iteration cap. Damping the update after
   continuation fixed it (THEORY.md 11.3). The stopping tolerances were not
   changed.
2. **Unattainable limits.** On the sample bracket a 25 MPa limit ended at
   34 MPa with no comment. The fully solid bracket already peaks at 29.8 MPa in
   the constrained voxels, so 25 MPa cannot be reached by any design. The tool
   now checks this first and reports the outcome at the end.

### Sample bracket with a stress limit (1 mm voxels, PLA, volume fraction 0.4)

| | No stress constraint | Limit 36 MPa |
|---|---:|---:|
| Iterations | 172 | 175 |
| Peak, constrained voxels | — | 35.2 MPa (met) |
| Post-check max, pull +x (all solid voxels) | 41.0 MPa | 37.9 MPa |
| Post-check max, side +y | 21.7 MPa | 26.1 MPa |
| Compliance pull +x / side +y | 1021.7 / 140.9 N·mm | 999.5 / 138.8 N·mm |
| Safety factor (yield 50 MPa) | 1.22 | 1.32 |
| Time per iteration | 0.37 s | 0.54 s |

The post-check maximum (37.9 MPa) is above the 36 MPa limit because it
includes the keep-solid rings around the bolt holes, which the constraint
leaves out. Note also that the side-load stress went *up*: both load cases are
only required to stay under the same limit, and the optimizer used that room.
The lower compliance in the constrained run is not a contradiction; the
problem is non-convex and the two runs ended in different local optima.

All thirteen test programs pass.

### Known limitations

- **Keep-solid regions are not constrained**, and that is where bolts and loads
  sit. The safety factor in the results table (which includes them) is the
  number to act on, not the constraint status.
- **Singular and staircase stresses** (THEORY.md 8.3) drive the constraint as
  much as real stress concentrations do; a sharp internal corner in the CAD
  part will dominate it. Fillet the part or keep such corners in keep-solid
  regions if they are not what you want optimized.
- **One extra solve per load case per iteration**, and stress-constrained runs
  on thin parts need many PCG iterations (the bracket: 120–250 per iteration
  in total).
- **Parameters P, q, α are fixed defaults** from the literature, not tuned per
  problem. Results are sensitive to P in particular.
- **Formulation**: compliance + volume + stress. "Lightest part that stays
  under the limit" (minimise mass) is not implemented.
- **App check**: a project with the stress constraint switched on (25 MPa, an
  unattainable limit) was run through the app in scripted mode; the note about
  the solid part's peak (29.8 MPa), the per-iteration peak read-out and the
  final "STRESS LIMIT NOT MET" all appear. Ticking the checkbox and typing the
  limit by hand were not exercised by me.
- Stress-constrained optimization at 1–2 M voxels has not been run.

---

## After milestone 6 — stresses at curved surfaces, final-part analysis, true CAD surfaces in the export

Not a milestone from the prompt. The stress evaluation had only been validated
on axis-aligned beams, and the safety factor is the output that gets acted on,
so it was tested against an exact solution with a curved boundary.

### What was found

Plate with a hole (exact peak 3.03 × remote stress). Peak von Mises stress of
the all-or-nothing voxel model, holes 8 / 16 / 32 / 64 voxels across:
**−25 %, −11 %, +2 %, +14 %, with no convergence**: every step of the staircase
is a small stress singularity. The caveat in milestone 5 ("mesh-dependent at
staircase surfaces") understated this.

### What changed

1. **Final-part analysis** after every optimization: the exported surface is
   turned into a partial-volume voxel model (stiffness in proportion to the
   fraction of each voxel inside the part), all load cases are re-solved, and
   the peak is extrapolated quadratically to the surface. Its safety factor is
   now the headline in the CLI and the app; the raw voxel table is still shown
   and labelled as unreliable at curved or stepped surfaces. The app's colour
   views show the final-part field.
2. **The export follows the original CAD surfaces.** The density field is
   clipped by a signed-distance ramp of the part. Before, a bolt hole came out
   as a smoothed staircase.
3. The peak's **location** and the peak **outside keep-solid regions** are
   reported, to tell a real stress concentration from a support or load
   singularity.

### Test results (`test_surface_stress`)

| Hole diameter in voxels | 8 | 12 | 16 | 24 | 32 |
|---|---:|---:|---:|---:|---:|
| Surface peak, error vs exact | −28.2 % | −10.7 % | −6.5 % | −2.7 % | −0.4 % |
| Threshold | reported | 15 % | 10 % | 5 % | 3 % |
| All-or-nothing raw maximum (same 3D plane-strain model) | −30.5 % | −21.0 % | −16.7 % | −8.1 % | −3.6 % |

Also asserted: the error shrinks with every refinement and is always an
under-estimate. Exported hole of radius 8 voxels: 8.002 ± 0.009 voxels with the
part ramp (thresholds 0.05), against 8.16 ± 0.21 without.

**How the thresholds were set.** Not a priori. The first version of the test
used linear extrapolation and coarse fill sampling with tolerances borrowed
from a 2D diagnostic, and failed one of them by a hair (10.1 % against 10 %).
Chasing that instead of loosening it showed that the coarse sampling had been
flattering the numbers by noise, and that linear extrapolation reads low on a
field this curved; quadratic extrapolation with fine sampling is what the
table shows. The thresholds are regression guards set from those measurements
with margin, and the test file says so.

### Effect on the sample bracket (1 mm voxels, PLA, 40 % volume, no stress constraint)

| | pull +x (200 N) | side +y (100 N) |
|---|---:|---:|
| Raw voxel maximum (milestone 5) | 41.0 MPa | 21.7 MPa |
| Final part, surface peak | 51.9 MPa | 28.8 MPa |
| … with keep-solid regions left out | 49.0 MPa | 23.4 MPa |
| Safety factor, before → now (yield 50 MPa) | 1.22 → **0.96** | 2.31 → 1.74 |

The peak for the pull case is on the top face of the base plate at the edge of
a bolt boss (41.5, 27.5, 6.0 mm), where the plate bends. A hand estimate
(200 N on a ~29 mm lever, 6 mm plate, full 40 mm width solid) gives 24 MPa, so
about 50 MPa at 40 % material beside a hole is plausible. The earlier safety
factor of 1.22 was optimistic. The bolt holes here are only 6 voxels across,
well under the ~12 needed, so the part was also run at 0.5 mm voxels (holes 12
across; 213 iterations, 1.9 s per iteration, 300 MB of GPU buffers):

| pull +x, final part | 1 mm voxels | 0.5 mm voxels |
|---|---:|---:|
| Surface peak, keep-solid regions left out | 49.0 MPa | 54.6 MPa |
| Surface peak, everything | 51.9 MPa | 61.8 MPa |
| … located at | plate face beside a bolt boss | rim of a fixed bolt hole |
| Safety factor from the overall peak | 0.96 | 0.81 |

Away from the supports the peak rose 11 %, which is the size of under-reading
the hole test predicts for 1 mm voxels on this part (the two runs are also two
different optimized designs, so this is indicative, not a convergence study).
The overall peak rose 19 % and moved onto the rim of a rigidly fixed hole: that
is the support singularity, which grows without limit under refinement. **For
parts held by rigidly fixed surfaces, read the "keep-solid left out" figure as
the material stress and the overall figure as an upper bound that depends on
the mesh.** The headline safety factor uses the overall peak, so it errs on the
safe side.

Export: compliance of the final part within 0.5 % / 3.8 % of the optimized
field, volume +0.8 % (it was −3.7 % with the staircase export), 12.1 g.

All fourteen test programs pass.

### Known limitations

- **Always an under-estimate on curved features**, by the amounts in the
  table; nothing corrects for it automatically.
- **The optimizer still uses the all-or-nothing model** at the part boundary,
  including in the stress constraint. Only the final check is improved.
- **Fill fractions cost memory and time**: 8³ samples per voxel, reduced
  automatically above 3e8 samples (so about 5³ at 2 M voxels, which is back in
  the noisy range). Sampling only the boundary voxels finely would fix that.
  *(Fixed afterwards, see "Fill fractions only at the boundary" below.)*
- The quadratic extrapolation is capped at twice the voxel value; at true
  singularities (sharp corners, supports, loads) the number is not meaningful
  either way.
- Validated on one geometry (a cylindrical hole) in plane strain. Fillets,
  3D-curved surfaces and thin walls were not tested separately.

## Fill fractions only at the boundary (HANDOFF item 4)

`voxelFill` now classifies voxel centres first and supersamples only voxels
whose centre is within half a voxel diagonal of the surface (any other voxel
lies entirely on one side of it, so its fraction is exactly 0 or 1). The
boundary voxels are sampled block by block (16³ voxels per block, triangles
binned by block footprint), so memory no longer grows with the grid and 8³
sampling is kept at every size. The old method stays as `voxelFillDense`, the
reference in `tests/test_fill.cpp`.

| | dense (before) | boundary only (now) |
|---|---:|---:|
| sphere, 13.8 k voxels: voxels that differ | | 0 |
| L-bracket at 1 mm, 143 k voxels: voxels that differ / time | 0.79 s | 0 / 0.10 s |
| L-bracket at 0.4 mm, 2.29 M voxels: samples per voxel | 5³ (capped) | 8³ |
| same: time, sample buffers | (573 MB) | 0.86 s, 2.1 MB per thread |

The results are bit-identical where the dense method was not capped. The one
place the cap had been active in the tests was the 32-voxel hole of
`test_surface_stress` (819 k voxels, 7³ samples): its surface peak error moved
from −0.4 % to −1.6 %, inside the 3 % threshold and still smaller than at 24
voxels across. The sum of fill fractions of a sphere 20.6 voxels across matches
the enclosed mesh volume to 2e-5.


## MMA on the GPU (HANDOFF item 2)

`src/gpu/mma_gpu.cu` ports every per-variable loop of the MMA update and of its
interior-point subproblem solver to kernels; the host keeps the control flow
and the (m+1)×(m+1) Newton solve, statement for statement as in
`src/core/mma.cpp` (THEORY 6.2). It is the default; `--mma-cpu` /
`"mma_on_gpu": false` selects the CPU class, which stays as the reference.

`tests/test_mma_gpu.cpp`, tolerance 1e-10 on the iterates (fixed beforehand):

| | max \|x_gpu − x_cpu\| |
|---|---:|
| Svanberg toy problem, 60 iterations | 2.9e-15 |
| separable problem, 2000 variables, 150 iterations | 9.2e-13 |
| one update of the cantilever 60×20×4 (volume constraint) | 2.8e-14 |
| same with two more constraints (m = 3) | 1.1e-15 |

Whole optimizations (`topopt_cli bench cantilever 60 4 20`, default settings,
174 iterations): history and final density file **bit-identical** between GPU
and CPU MMA. With top3d settings and MMA (no continuation, stops at the 200
iteration cap without converging; the design change keeps oscillating between
0.03 and 0.12) the first 97 iterations are identical and from iteration 98 the
printed objective differs in the sixth digit; the final compliance agrees to
all printed digits. That run is chaotic in the sense that the design variables
are rounded to float after every update, so a 1e-12 difference eventually
flips a rounding; nothing converges there to be compared.

Time per update (separable test problem, including host↔device copies) and
time per optimization iteration (cantilever, median of iterations 3–12, one
load case, PCG 7–8 iterations per solve):

| | CPU MMA | GPU MMA |
|---|---:|---:|
| update, 512 k variables, m = 1 / 3 | 0.53 / 0.63 s | 0.10 / 0.13 s |
| update, 2.1 M variables, m = 1 / 3 | 1.59 / 2.25 s | 0.33 / 0.74 s |
| optimization iteration, 128×64×64 (524 k voxels) | 0.77 s | 0.26 s |
| optimization iteration, 256×64×128 (2.1 M voxels) | 2.26 s | 0.83 s |

On the L-bracket of `test_stress_opt` (`topopt_cli bench lbracket 96 8 96
--volfrac 0.4 --rmin 2.5`) the two paths agree to every printed digit for the
first 28 iterations (22 with the stress limit), then a 1e-7 difference in the
design change appears: an MMA difference of ~1e-12 has flipped the float
rounding of a design variable, and the non-convex path amplifies it from
there. Final results:

| | CPU MMA | GPU MMA |
|---|---:|---:|
| compliance only: iterations, compliance | 182, 47.2047 N·mm | 179, 47.2083 N·mm (+0.008 %) |
| stress limit 4.908 MPa: iterations, compliance | 207, 49.2555 N·mm | 209, 49.2070 N·mm (−0.10 %) |
| time per iteration (compliance only / stress limit) | 0.172 / 0.262 s | 0.100 / 0.165 s |

This is the size of difference any change of summation order produces on this
problem; it is not a change of method. How sensitive the stress-limited run
is: with the CPU path and the limit given as 4.904 MPa instead of 4.908 MPa
(−0.08 %) it takes 223 iterations and ends at 50.03 N·mm (+1.6 %). The
milestone 6 table (219 iterations, 49.80 N·mm) was made with the limit
0.7 × 7.006… computed inside the test, so it is not reproduced exactly by
either CLI run; the CPU path does reproduce the compliance-only row (182
iterations, 47.21 N·mm) exactly.

The cost is GPU memory: 15 n + 2 m n doubles (n = design voxels), 80 MB at
512 k and 300 MB at 2 M voxels with m = 1 (`estimateGpuBytes` now includes
it). The GPU's double-precision rate (1/64 of single on this card) limits the
speed-up; the updates are a small part of the iteration now.

## Lightest part that is strong enough (HANDOFF item 3)

`Formulation::MinVolume` (CLI `--min-volume`, app "goal", project
`"formulation": "min_volume"`): minimize the volume fraction subject to the
stress p-norm per load case (section 11) and/or a compliance limit per load
case, starting from the full design space. THEORY section 13.

`tests/test_min_volume.cpp` (tolerances fixed beforehand):

| | measured | criterion |
|---|---:|---|
| per-case compliance gradient, CPU vs FD (best step), 2 cases × 2 β | 4.7e-8 … 6.3e-8 | 1e-5 |
| GPU per-case gradient vs CPU, rel. L2 | 3.8e-8 … 1.1e-7 | 1e-3 |
| L-bracket a: min compliance at volume 0.4 | 179 its, C₀ = 47.208 N·mm, peak 7.012 MPa | converged |
| b: min volume, compliance ≤ C₀ (the dual of a) | 185 its, volume 0.3925, C = 47.208 | \|V − 0.4\| ≤ 0.03, C ≤ 1.02 C₀ |
| c: min volume, peak ≤ 7.012 MPa | 212 its, volume 0.2049, peak 7.014 MPa | V ≤ 0.42, peak ≤ 1.15 × limit |

(b) found a design 1.9 % lighter than (a) with the same compliance (4.5 %
lighter with the earlier move limit of 0.2): the minimum-compliance run at 0.4
had stopped in a local optimum. That is the non-convexity of SIMP showing, not
an error; the duality check passes.

**What went wrong first, and the fix.** Case (c) at first ended with a NaN
design. With the move limit of 0.2 the volume fell from 1 to 0.11 in eight
iterations while the peak stress went to 30–400 MPa (limit 7) and never came
back; the CPU MMA reproduces the same trajectory, so it is not the GPU port.
Removing material raises the stress roughly like ρ^(q−p), and MMA's convex
approximation of that over a step of 0.2 is poor; once the limit is overshot
several-fold the subproblem cannot recover. Starting at p = 3 instead of the
continuation did not help (same collapse). A move limit of 0.05 did, for both
start values (L-bracket, 1 mm voxels):

| | p from 1 (default) | p fixed at 3 |
|---|---:|---:|
| iterations, stop | 308, objective plateau | 240, objective plateau |
| volume fraction | 0.2042 | 0.2031 |
| peak relaxed von Mises (limit 7.012) | 7.019 MPa | 7.020 MPa |
| time per iteration | 0.19 s | 0.39 s |

So `MinVolume` caps the move limit at 0.05 (`Optimizer::moveLimit`). The
lightest design meeting the peak stress of the compliance design weighs half as
much (0.20 vs 0.40): a stiffness-optimal design is far from stress-optimal.

## Partial-volume voxels inside the optimizer (HANDOFF item 5)

`OptSettings::partialVolume` (CLI `--partial-volume` for run-setup, app
checkbox "partial-volume boundary", setup file `"partial_volume": true`; off by
default) gives problems built from geometry a fill fraction per voxel
(`Problem::fill`, `applyPartialVolume`); stiffness and volume are scaled by it
and voxels less than half inside are left out of the stress constraint. THEORY
section 14. The CPU reference (`chain_ref.cpp`) has the same model.

`tests/test_partial_volume.cpp`:

| | measured | criterion |
|---|---:|---|
| CPU gradients vs FD with a random fill field (compliance, volume, 2 stress p-norms; β = 0 and 4) | ≤ 5.6e-7 at the best step | 1e-5 |
| GPU vs CPU: objective, volume, p-norms; gradients rel. L2 | ≤ 1.1e-7; ≤ 2.2e-7 | 1e-4 … 1e-6; 1e-3 |
| fill = 1 everywhere vs no fill field | bit-identical (volume: identical) | bit-identical |

Plate with a hole (plane strain, exact peak 26.93 MPa), the optimizer's own
stress measure (largest relaxed von Mises at density 1 within three hole radii):

| hole across | partial volume | all-or-nothing | c* partial volume | c* all-or-nothing |
|---:|---:|---:|---:|---:|
| 12 | −23.5 % | −21.0 % | 0.91717 | 0.91731 |
| 16 | −18.3 % | −16.7 % | 0.91721 | 0.91747 |
| 24 | −13.4 % | −8.1 % | 0.91721 | 0.91727 |
| 32 | −10.6 % | −3.6 % | 0.91720 | 0.91732 |

The partial-volume values fall smoothly and monotonically, always below the
exact peak: they are the stress about 0.6–0.7 voxels inside the surface (the
Kirsch gradient at the hole is −7S/a). One threshold was revised (10 % → 12 %
at 32 across, reason in the test header). The all-or-nothing values are closer
here, but for the wrong reason: the staircase adds spurious stress
concentrations that happen to offset the same depth bias; in the 2D study
(`diag_stress_hole`) the same measure passes the exact value and keeps growing
(+2 %, +14 % at 32, 64 across). Compliance (c* = C E / (S² V), resolution
independent in the continuum) is converged to 3e-5 with partial volume at 12
voxels across, three times closer than all-or-nothing.

**What this means in practice.** The option makes the optimizer's stress
measure smooth and predictable at original curved surfaces (it under-reads by
roughly 1.4-1.7 h/a, relative, at a hole of radius a); it does not make it accurate
at the surface. The final-part analysis (section 12) remains the number to
check. Default off, because it changes results; turn it on for parts whose
critical stress is at original holes or fillets.

## Smaller items (HANDOFF item 6)

- **Under-constrained supports** (`src/core/supports.cpp`, THEORY section 15):
  every load case of every face-connected piece of the part is checked for
  rigid-body motions its supports leave free, before any solve; the warning
  names the motion ("rotation about the axis along (1, 0, 0) through
  (4, 2, 2) mm"). Shown in the app's setup warnings and printed by every CLI
  run. `tests/test_supports.cpp`: six configurations with known answers (clamped
  face, one fixed node, vertical-only support, a fixed line, an unsupported
  second piece, symmetry supports), all exact.
- **Saved projects and face numbers**: `saveSetup` stores a fingerprint (area,
  centroid, mean normal) of every selected face; on load `rematchFaces` checks
  each id against it, re-points it to the face that matches if the numbering
  changed, and drops it with a message if no face matches (app status line,
  CLI note). `tests/test_fingerprint.cpp`: unchanged mesh, permuted face ids,
  edited geometry.
- **Pressure loads** (`ItemKind::Pressure`, app "Add pressure", setup
  `"pressure_MPa"`): p h² on every boundary quad of the voxel model along its
  inward normal. `tests/test_pressure.cpp`: resultant on a flat face exact
  (−100.000 N), zero on a closed surface, and −70 N on half a cylinder against
  −p · projected area = −73 N (one voxel row of staircase, as expected at
  1 mm voxels on a 7.3 mm radius).
- **App at large grids**: the result surface (isosurface or the smoothed
  export surface) is now extracted on a worker thread, so moving the density
  threshold or smoothing slider no longer freezes the window for the
  extraction time (0.6 s and up at 2 M voxels). Scripted screenshots wait for
  the current surface.
- **Not done**: a Galerkin coarse operator for the high PCG counts on thin
  parts, and the comparison with MATLAB/Octave `top3d` (neither is installed;
  installing one is the user's call). Semi-coarsening: see below.

Sample bracket (`run-setup samples/l_bracket.topopt.json`, 1 mm voxels) with
and without `--partial-volume`: weighted compliance 1091.0 vs 1092.1 N·mm,
final-part surface peak 51.95 vs 51.94 MPa (pull case), 0.41 vs 0.29 s per
iteration. At this resolution the bracket's critical stress is not at a
resolved original surface, so the option changes little here.

## Only the part on the GPU (HANDOFF item 1)

Every multigrid level now stores node and voxel arrays only for the part's
voxels and the nodes touching them, with grid ↔ stored maps (THEORY section
16). Dense problems (every voxel in the part, e.g. the box benchmarks) keep
the old direct indexing.

Sample bracket, 2 load cases, `run-setup … --h <h> --max-iter 12`, GPU memory
as reported by the run (all solver, pipeline and GPU-MMA buffers; the CUDA
context of ~400 MB comes on top), time per iteration as the median of
iterations 3–12:

| | 0.5 mm: before | 0.5 mm: now | 0.25 mm: before | 0.25 mm: now |
|---|---:|---:|---:|---:|
| grid / part voxels | 1.15 M / 194 k | | 9.18 M / 1.56 M | |
| GPU buffers | 325 MB | 93 MB (÷3.5) | 2569 MB | 719 MB (÷3.6) |
| time per iteration | 1.03 s | 0.45 s | 7.98 s | 3.75 s |
| history (objective, change, PCG iterations, 12 its) | | identical to all printed digits | | identical to all printed digits |

The density files are not bit-identical: the dot products sum the same terms
in a different order (THEORY 16). The HANDOFF target was "about a fifth"; the
reduction is 3.5×. What remains is mostly per stored node (CG vectors and
displacement + load per load case, ~220 B per node with two cases) and the
GPU MMA, which this session added (15 + 2m doubles per design voxel, 26 MB of
the 93 MB at 0.5 mm). The grid-sized parts left are the maps (8 B per grid
voxel) and the Dirichlet masks (1 B per grid node). `estimateGpuBytes` counts
the stored entries exactly once the voxels exist (CLI `voxelize`, app after
"Preview voxels"): 83 / 645 MB for one load case at 0.5 / 0.25 mm, which with
the second case's 48 B per node is within 3 % of the measured 93 / 719 MB.

0.25 mm (1.56 M part voxels, 28 M dofs on the full grid) now fits in 0.72 GB
instead of 2.6 GB, so the prompt's "1–2 M voxels on a 4 GB GPU" holds for this
part with room for several load cases.

Tests: all pass unchanged. Where the part does not fill its grid, results
differ only by summation order, e.g. the L-bracket of `test_stress_opt`
(96×8×96 box with a re-entrant cut-out): compliance-only 47.208 → 47.212 N·mm
(179 iterations both), stress-limited 49.28 → 49.29 N·mm (214 → 208
iterations); `test_min_volume` case c 0.2049 → 0.2022 volume. These are the
non-convex path amplifying round-off, as documented for the GPU MMA above; on
the bracket at 0.5 and 0.25 mm the first 12 iterations agree to every printed
digit.

## Semi-coarsening for thin plates (HANDOFF item 6)

When full coarsening stops with more than 20 000 coarsest dofs, the hierarchy
keeps halving the axes that still can, with box-shaped coarse elements (own
element matrix, per-axis Jacobi scaling, own eigenvalue bound; THEORY 3.6).
Hierarchies that full coarsening handles are unchanged (all earlier tests give
the same numbers).

`tests/test_semicoarsen.cpp`:

| | measured | criterion |
|---|---:|---|
| keBox(1,1,1) − KE0, keBox(2,2,2) − 2 KE0 (relative) | 0, 0 | 1e-13 |
| keBox(4,4,1): zero-energy modes | exactly 6 (7th eigenvalue 1.2e-3 of the largest) | 6 |
| plate 64×64×2 vs direct solve, full coarsening (2 levels) | 4.1e-10, 16 PCG its | 1e-7 |
| same, semi-coarsening forced down to 2×2×1 (6 levels) | 4.2e-10, 196 PCG its | 1e-7 |
| plate 320×320×2: full coarsening only | refused (155 526 coarsest dofs) | — |
| same, default (levels 320² ×2, 160² ×1, 80² ×1, 40² ×1) | 37 PCG its to 1e-6, 0.68 s with setup | converges |

Semi-coarsened levels are weaker smoothing levels: their elements are
anisotropic (4:1 at 40×40×1 here, 32:1 in the forced case), and point Jacobi
smooths poorly across the long direction. That is why semi-coarsening only
starts when the coarsest level would otherwise be too big, and stops as soon
as it is below 20 000 dofs. Line smoothing or a Galerkin operator would be the
next step if thin plates turn out to be common.


## The app at 1.5 M voxels (HANDOFF item 6)

Scripted full session (`topopt_app --project <bracket at 0.25 mm, max 40
iterations> --run --result-view stress --screenshot …`): 9.18 M-voxel grid,
1.56 M part voxels, two load cases. The window stayed responsive through the
run, 3.65 s per iteration, 719 MB of GPU buffers as reported by the app (its
estimate before the run: ~720 MB), whole session including the final-part
analysis and the stress view 202 s. Checked by looking at the screenshot; the
run was capped at 40 iterations (p = 2.75, still gray), so the numbers in it
are not a design result.

## Smoother interval (from HANDOFF "PCG iterations on thin parts")

`tests/diag_smoother.cpp` measures PCG iterations and solve time against the
Chebyshev degree and the interval ratio on the sample bracket part-way through
a run. Ratio 4 → 30 (degree 3): 79 → 63 iterations at p = 2.75, 144 → 120 at
β = 16 (solve time −20 % / −17 %); the dense 128×64×64 cantilever goes from 8
to 6 iterations per solve. Higher degrees save iterations but not time. The
default is now 30 (THEORY 3.3); all 22 test programs pass with it. Results of
optimizations change by the usual solver-tolerance amount (the PCG stops at a
different iterate within rtol).


## Setup checks and a clearer app

The app now checks the setup while it is being made and explains problems in
plain language, instead of reporting a one-line technical message after Run.

- **"Ready to run?"** (top of the Optimize panel): instant checks on every
  edit (each enabled load case has a support, all of X/Y/Z held, a load that
  is not only on fixed faces, faces that still exist, goal settings), then,
  0.4 s after the last edit, checks on the voxel model in the background
  (everything building the problem would reject, supports that leave a motion
  free, separate unsupported pieces, keep-solid regions that use up the volume
  budget, regions too thin for the voxel size). Each problem is a card: what
  is wrong, why it matters, numbered steps to fix it, and buttons that jump to
  the load case or highlight the faces. Run stays disabled while errors remain.
- Every error the program can raise (loading, voxelizing, solver, GPU) is
  translated into the same kind of card (`explainError`).
- Step headers carry a status mark (done / warning / problem); a banner at the
  top of the setup panel says what to do next; a welcome screen with the four
  steps and a "Try the sample bracket" button; a status bar with run progress
  and the mouse controls; Segoe UI fonts, a new colour theme and a gradient
  viewport background; DPI-aware sizes.

`src/core/diagnose.{h,cpp}`, tested by `tests/test_diagnose.cpp`: eight
scenarios with known verdicts (nothing defined, a support fixing only Z, a load
on the fixed face, a correct setup, a separate unsupported piece, keep-solid
share against two volume fractions, eleven of the program's error messages,
and the sample project), all as expected. Checked in the app by screenshots of
the welcome screen, a fresh part, two broken versions of the sample and a run.

## Generate a part from features: phase 1

`docs/GENERATE_PLAN.md` phase 1 is in: features (hole mount, bolt pattern,
pad, tube / rod, block) and keep-outs as exact shape functions, an envelope
with margins, supports and forces on features, the voxel problem built from
them, a smoothed export with exact feature surfaces (THEORY section 17), setup
checks, project files (`*.generate.json`), the CLI command
`topopt_cli generate`, and a "Generate a part" mode in the app (welcome
screen, or open a generate project).

`tests/test_generate.cpp` (tolerances fixed beforehand; three were revised
after investigation, each recorded in the test header):

| | measured | criterion |
|---|---:|---|
| exported volume of each feature vs analytic (5 shapes, 0.5 mm voxels) | -0.58 ... -0.09 % | 1 % |
| voxel-model volume of each feature | -0.26 ... +1.78 % | 5 % |
| exported hole radius (4 mm) | 3.9994 +- 0.0018 mm | 0.02 mm, 0.02 mm |
| load resultants | 1.6e-13 N | 1e-9 N |
| smoothing: facet error of a filtered rod, smoothed / plain | 0.74 (4.9 -> 3.6 deg) | <= 0.85 (regression guard) |
| project file round trip; checks on good and broken setups | as expected | exact |
| example bracket, GPU: one connected piece holding all features, volume 0.150, watertight, vertices inside feature material <= one export step (0.16 mm) | yes | yes |

Revisions and findings, in short:

- A block tilted exactly 45 degrees and centred on the voxel lattice had
  -5.6 % voxel volume: an independent lattice count gives exactly that (rows of
  voxel centres all on one side of the faces); a generic tilt gives -0.26 %.
  Sampling, not shape; the exported surface was within 0.17 %.
- Smoothing: the target "half the radius scatter" of a binary rod failed
  twice. A binary rod of radius 3 voxels is a polygonal prism, which no
  non-shrinking smoother should round; the input is now what the optimizer
  exports (filtered density) and the measure the facet error of the normals.
  The gain is about a quarter, not half; the threshold is a regression guard.
- A render showed ridges on the bosses; measuring found exported vertices
  inside a boss, which turned out to be a design error in the example: one
  wall bolt's "keep clear" bolt path ran straight through the load hole's
  boss. The example was moved and the checker now warns whenever a bolt path
  cuts through another feature (not only its centre).

Example (`samples/wall_bracket.generate.json`: two wall bolts, a hanging
200 N load 60 mm out, PLA, 15 % of the envelope, 1 mm voxels):
`topopt_cli generate samples/wall_bracket.generate.json --export part.stl`
converges in 179 iterations (37 s), 20.7 g, watertight STL, final-part safety
factor 3.07. In the app the same run took 179 iterations and showed the
stress view on the exported surface.

## Generate a part: phase 2 (torques, masses under g-loads)

Loads on features are now a force, a torque (N mm, any axis; "about the
feature axis" button) or masses (grams, with an offset of their centre) that
every load case pushes with its own g-load (THEORY 17.6). Forces, torques and
mass loads are spread over the feature's interface as the smallest nodal
forces with exactly the requested resultant force and moment. Project files
store `torque_Nmm`, `masses` and per-case `g_load`; old files load unchanged
(g-load defaults to 1 g down). The app draws torques as orange arcs and masses
as a cross with an arrow along the g-load.

`tests/test_generate_loads.cpp` (tolerances fixed beforehand, none revised):

| | measured | criterion |
|---|---:|---|
| distributeLoad, 57 random points: force / moment error | 1.1e-16 / 1.9e-16 | 1e-9 |
| torque on a hole: net force; moment about two points | 2.0e-13; 1.3e-12, 2.2e-13 | 1e-9 |
| offset mass, two g-loads: force; moment about the mass | <= 1.3e-13; <= 8.3e-14 | 1e-9 |
| end torque, pure bending, vs M L / (E I) | -0.37 % | 2 % |
| end torque, torsion, vs T L / (G beta a^4) | -0.60 % | 3 % |
| project file, checks (mass-only and torque-only cases count as loaded; 0 g and zero g-load reported) | as expected | exact |

Finding: the motor-arm sample showed a false "Motor mount lies inside keep-out"
warning: the check tested the feature's centre point, which for a bolt pattern
is empty. It now samples the feature's material (as the bolt-path check does);
regression test added.

Example (`samples/motor_arm.generate.json`: two frame bolts, a 16 x 19 motor
mount 80 mm out with a shaft keep-out, case "Full thrust" 12 N up plus
150 N mm motor torque, case "Hard landing" 8 g on a 32 g motor and 5 g
propeller above the mount; PLA, 20 %, 0.75 mm voxels): 173 iterations
(100 s), 11.3 g, watertight, final-part safety factor 4.81; no exported
vertex inside the shaft keep-out (closest 3.998 mm from the axis, radius
4 mm). The export encloses 10.5 % less volume than the optimized field and
is 16 % more compliant (reported by the final-part check). Not investigated
yet; a likely cause is that thin members (1.5 mm filter radius at 0.75 mm
voxels) carry much grey material that the 0.5 iso level cuts away. The
loads are not involved: the field-to-export comparison uses the same loads.

## Generate a part: phase 3 (free bodies)

A load case without supports is now a free body (a frame in flight): the
loads are balanced by the inertia of the masses (rigid-body linear and
angular acceleration), the part is held by a statically determinate 3-2-1
support that carries no force, and deflections are reported relative to a
reference feature (automatic: the one with the most mass; selectable under
"Free bodies" in step 3). The checker accepts unsupported cases with masses
(a tip card shows the acceleration), and explains the cases that cannot be
balanced (no masses and unbalanced loads; masses on one line under a twist
about it). THEORY 17.7.

`tests/test_generate_free.cpp` (tolerances fixed beforehand; one test-setup
revision recorded in the header: the check-test beam had no margin, so the
full check rightly reported "no room", unrelated to free bodies):

| | measured | criterion |
|---|---:|---|
| asymmetric free beam: acceleration, angular acceleration vs hand values | 2e-14, 5e-16 | 1e-9 |
| loads after inertia relief: net force / moment | 1e-14 / 6e-15 | 1e-9 |
| hold: 6 DOFs on 3 nodes, constraint matrix regular | yes (det 0.1) | yes |
| free-free beam vs simply supported Timoshenko | -0.57 % | 3 % |
| free beam compliance vs 2 x half model with symmetry plane | 4e-11 | 1e-4 |
| relative deflection and compliance with the hold moved | 0, 3e-8 | 1e-3 |
| checks (free with masses: tip; without: error; squeeze builds; single mass under twist: error) | as expected | exact |
| optimized free symmetric part: one piece, volume 0.2, mirror asymmetry | 1, 0.2000, 0.0005 | 1, +-0.005, 0.05 |

**Found on the way: the export and the voxel model disagreed at the envelope**
(THEORY 17.8). The free quad sample's export had 39 % less material than the
optimized design and was twice as compliant. A first guess (members too thin
for the filter radius) was tested and rejected: the loss stayed at 31 % with
filter radii of 2 and 3 voxels. A layer-by-layer count showed the design is
two skins in the outermost voxel layers, whose centres lay exactly on the
envelope face: counted whole by the voxel model, cut in half by the export.
Fixes: envelope rounded to whole (even) voxel counts; density continued
beyond the envelope; export sampling grid one voxel larger (its first
regression test failed at -8.6 % until this last change). New part 8 of
`test_generate.cpp`: envelope faces on voxel faces; full design export vs
voxel model -0.14 % / -0.09 % (h = 1 / 0.7 mm); one-voxel skins -3.0 % / -2.0 %
including the features (skins alone -0.4 % / -0.25 %).

| sample | export vs optimized field: volume, compliance (before -> after) |
|---|---|
| quad_free (new) | -38.7 % / +113 % -> -2.0 % / -0.9 % |
| motor_arm | -10.5 % / +16 % -> +0.8 % / +0.3 % |
| wall_bracket | safety factor 3.07 -> 3.24 |

Example (`samples/quad_free.generate.json`: 150 mm-class quad, four motor
mounts with 6 N thrust and alternating 60 N mm torques ("Punch-out", 6.97 g)
and a 15 N side hit on one motor ("Arm strike", 5.08 g and 1510 rad/s^2), no
supports, 307 g of motors, flight controller and battery; PLA, 12 %, 1 mm
voxels): 172 iterations (170 s), 23.7 g, watertight, final-part safety factor
39.5, deflections relative to the flight stack.

App: the "Ready to run?" cards of a run could show up blank in scripted
screenshots (cards measured one frame late); cards now keep their layout per
issue and screenshots wait three frames.

## Generate a part: phase 4 (deflection limits, gram budgets)

A feature can get a **deflection limit** per load case (mm; in any direction
or along a direction; relative to the supports, or for a free body to the
reference feature). Limits are optimization constraints (one extra adjoint
solve each per iteration) in both goals; "lightest part within limits" can now
run on deflection limits alone. "Stiffest part" takes a **budget in grams**
instead of a volume fraction. The CLI and the app's results report each
limit for the optimized field and the final part. THEORY 17.9.

`tests/test_deflection.cpp` (tolerances fixed beforehand; one revision, in the
header):

| | measured | criterion |
|---|---:|---|
| CPU adjoint gradient vs FD, three limit types x two (p, beta) | 2e-8 .. 3e-7 | 1e-5 |
| GPU vs CPU: q, gradient | <= 9e-8, <= 1.2e-7 | 1e-4, 1e-3 |
| relative measure under a rigid motion | 6e-14 | 1e-12 |
| min volume: deflection limit vs equivalent compliance limit (volume) | 5e-10 | 2 % |
| ... deflection / compliance at the limit | 5e-6 / 5e-6 | 2 % |
| duality: min compliance at that volume vs F x limit | +0.65 % | 7 % |
| free part, limits on both motors: q / limit, volume | 1.000, 0.136 < 0.2 | 0.95-1.02, < 0.2 |
| gram budget round trip; checks; project file | exact | exact |

Revision: the free-part run first limited one motor only and diverged
(volume NaN): minimum volume cut off the other arm, whose thrust no limit
covered. A modelling trap, not a gradient error (all gradient checks pass);
the checker now refuses minimum volume with deflection limits only unless
every loaded feature is limited (or the stress constraint is on), and the test
limits both motors.

Example (`samples/wall_bracket_light.generate.json`: the wall bracket as
"lightest part" with the load hole limited to 0.2 mm along the load and a
25 MPa stress limit): 200 iterations (85 s), volume 0.112, 15.0 g (the
stiffest-part bracket at 15 % is 20.7 g), deflection 0.200 mm optimized /
0.202 mm final part, final-part safety factor 2.91. The deflection limit is
the active one (peak stress 11 MPa).

## Generate a part: phase 5 (symmetry, flat plate)

Step 2 has "Shape rules": mirror planes (X, Y, Z), N-fold rotational symmetry
about an axis, and a flat plate (2.5D) along X, Y or Z, combinable, about the
envelope's centre (or a custom centre). They act on the generated material;
the features stay as placed, with a warning when they do not follow a rule.
THEORY 17.10.

`tests/test_shape_rules.cpp` (tolerances fixed beforehand; one revision):

| | measured | criterion |
|---|---:|---|
| groups: images share a group (mirror X, X+Y, 4-fold, flat) | 0 misses of 40k-90k | 0 |
| FD of a group variable vs sum of element gradients | 1.2e-8 | 1e-5 |
| mirror rule: design / physical asymmetry | 0 / 0 | 1e-6 / 1e-5 |
| mirror rule: compliance vs no rule (symmetric problem) | +0.07 % | 3 % |
| flat plate: column spread of the design; export layer difference | 0; 0.0002 | 1e-6; 0.02 |
| flat plate vs 3D compliance | +50 % (less freedom) | >= -1 % |
| checks, project file | as expected | exact |

Revision: the first flat-plate run had columns split by a boss into two
groups (above and below it), which could differ, so the part was not an
extrusion; the rule now joins the whole column.

Example (`samples/quad_plate.generate.json`: the free quad as a flat plate
with 4-fold and X/Y mirror symmetry, 6 mm thick, 15 %): 184 iterations
(120 s), 18.3 g, export +0.6 % vs the field, final-part safety factor 9.8; an
X frame with a centre plate and motor pods, cut-from-sheet ready.

## Generate a part: phase 6 (support-free printing; erosion-robust design)

"Printable without supports" (step 5, with a build direction): Langelaar's
overhang filter, so every bit of material rests on material below it within
45 degrees, the lowest envelope layer being the build plate (THEORY 17.11).
Works for imported parts too. "Erosion-robust design (experimental)": the
robust formulation (THEORY 17.12); its minimum-size guarantee was not
confirmed, see below.

`tests/test_manufacturing.cpp` (tolerances fixed beforehand):

| | measured | criterion |
|---|---:|---|
| overhang filter adjoint vs FD, six build directions | <= 2.1e-7 | 1e-6 |
| dense prints / floating block / base layer | 1.000 / 0.012 / exact | >= 0.99 / <= 0.05 / exact |
| full chain through the filter vs FD (CPU) | 1.4e-7 | 1e-5 |
| GPU vs CPU: objective, volume, gradient | 3e-8, 3e-9, 8e-7 | 1e-4, 1e-5, 1e-3 |
| robust: eroded compliance + gradient, dilated volume + gradient, nominal volume vs reference | 2e-8 .. 5e-7 | 1e-4 .. 1e-3 |
| bracket +Z: unsupported share without / with the filter | 1.76 % / 0.00 % | with <= 1 % |
| bracket -Z: unsupported share without / with the filter | 2.24 % / 0.00 % | with <= 1 % |
| bracket, compliance cost of the filter (+Z / -Z) | +3.5 % / +1.5 % | reported |
| robust: thin share (< 3 mm) without / with the rule | 6.05 % / 5.51 % | **not met** (<= 5 % and <= half) |

**Not met, and reported as such**: the minimum-member-size criterion. A first
measure (1st percentile of local thickness) read the same 1.83 mm with and
without the rule (surface staircase), so it showed nothing; the replacement
(opening with a 3 mm ball, set before running) found 6.05 % vs 5.51 %, 90 % of
it next to features, holes and the envelope (where the method has no
guarantee), the interior already ~3 mm wide in both (0.7 % vs 1.5 %); a run at
8 % volume gave 13.7 % vs 12.4 %. Part 6 of the test is now a report, the
option is labelled experimental and promises no size; the filter radius is
what sets member size. Possible next steps (not done): a benchmark where the
filter alone produces thin interior members, and treating the envelope
boundary for the robust filter (padding).

Example (`samples/wall_bracket_printable.generate.json`: the wall bracket,
printable along +Z): the arm's underside becomes 45-degree slopes and arches
with short legs to the build plate; 186 iterations, compliance 30.8 N mm
(29.7 without the rule).

## Generate a part: phase 7 (templates, quad-frame demo)

"Start from a template" in the generate window (and "Template: quadcopter
frame" on the welcome screen): a multirotor frame (3-8 motors, wheelbase,
motor and stack patterns, prop size, plate thickness, masses, thrust, motor
torque, landing g, arm-strike force) and a bracket between two bolt patterns.
CLI: `topopt_cli generate --quad <file> [--motors n] [--wheelbase mm]` writes
the frame template. THEORY 17.13.

`tests/test_templates.cpp` (CPU; tolerances fixed beforehand, none revised):
3, 4, 6 and 8 motors pass the checks (4 motors without a single warning),
motors on the wheelbase circle to 1e-13 mm, punch-out acceleration equal to
(n T - M g)/M to 1e-14, alternating torques cancel (spin <= 2e-11 rad/s^2),
landing supported, strike spins the frame; the bracket template's loads sum
to the force to 1e-12 N; the frame survives the project file.

Demo (`samples/quad_250.generate.json`, the default template: 250 mm
wheelbase, 4 x 32 g motors on 16 x 19 patterns, 30.5 mm stack, 180 g battery,
5-inch props, 5 mm PLA plate, 8 N thrust and 100 N mm torque per motor, 5 g
landing, 20 N arm strike; 15 % of the envelope, 1 mm voxels):

| | value |
|---|---|
| iterations, time | 179, 625 s (3.5 s / iteration, 3 load cases, 0.24 M voxels) |
| part | 53.9 g PLA, watertight, export -1.3 % vs the optimized field |
| final-part safety factor | 9.86 punch-out, 17.4 landing, 8.20 arm strike |
| largest movement (relative to the stack) | 2.9 mm punch-out (motors), 0.84 mm arm strike, 0.38 mm landing |

The frame is strong enough by a wide margin but flexible at full throttle
(2.9 mm at the motors): a deflection limit on the motor pods (phase 4) or a
stiffer material is the next step for a flyable frame.

Observation, not investigated: both quad results (this one and the 2.5D
`quad_plate` of phase 5) have a thin rail along the envelope's outer edge
linking neighbouring motor pods. It may be a real stiffening ring (against the
arm strike and motor torques) or a domain-boundary effect of the density
filter (renormalised at the edge, which makes material there cheap); a run
with a larger margin or a round envelope would tell.

## No floating material, nothing thinner than 2 mm (docs/THICKNESS_PLAN.md)

Requested after the phase-7 quad showed floating pieces. Measured first: the
floating pieces were 45-degree chains of single voxels (thin diagonal members
the finite-element model joins through shared nodes) and the export slivers
where they met a boss. Implemented in the plan's order, each step committed
after its tests:

1. Wall thickness by inward rays (THEORY 17.14, `test_wall_thickness`).
   "Before" report vs 2 mm: quad_250 26 % of the surface thinner, wall bracket
   (light) 27 %.
2. Floating material removed in the final stage, export slivers dropped
   (17.15, `test_connectivity`; one criterion revised: the voxel-model
   compliance rises when false load paths are removed, the exported part's
   does not).
3. Filter padding at the envelope (17.16, `test_filter_pad`).
4. Geometric length-scale constraint (17.17, `test_min_thickness`). A bug in
   step 3 (the padded normalisation also applied in the unfiltered analysis
   of a finished design) passed every first criterion while the final part's
   compliance read 2.4e6 N mm; found from the printed numbers, fixed, and
   criteria added (analysis = optimizer compliance; final part <= 1.5 x the
   design without the rule).
5. Setting "minimum member thickness" (2 mm default for setups made in the
   app), voxels auto-refined to a third of it, warnings for thinner features,
   wall-thickness view and summary in the app, CLI report. Varying voxel sizes
   were considered and not chosen (the plan says why).
6. Coarse-to-fine speed-up: not done (optional; listed as a next step).

| wall bracket, 2/3 mm voxels | thinner than 1.67 mm | thinner than 2 mm | final-part compliance |
|---|---:|---:|---:|
| no rule | 5.2 % | 9.2 % | 29.3 N mm |
| robust option (experimental) | 2.1 % | 6.0 % | 31.2 N mm |
| **2 mm minimum** | **0.000 %** | 1.1 % | **29.0 N mm** |

Full 3D test (`samples/bracket_3d.generate.json`, report in
docs/progress/bracket-3d-test.md): three mounting directions, one along
(1, 1, 1), a pipe keep-out, two load cases; 2.06 M voxels, 203 iterations,
9 min; one piece, 0.08 % of the surface under 1.67 mm, 71 g PLA, final-part
safety factor 1.92.

Also fixed on the way: input widths in the app were not scaled for high-DPI
displays (empty fields at 200 %); the voxel panel's estimate ignored the
refined voxel size; `--hide-ui` for screenshots of the 3D view only.

## Volume study of the 3D bracket (2, 4, 6, 8 %)

Report with STL links: docs/progress/bracket-3d-volume-study.md. The first
2 % run diverged (uniform start at density 0.015: compliance x600 in four
iterations, volume up to 0.18). Volume continuation (THEORY 17.18) fixed it;
`test_volume_continuation` reproduces the divergence on 2 mm voxels without
continuation (compliance jump x1.9e6, volume 0.11) and passes with it (volume
within 4.5 % of the falling limit, jumps <= x1.34, 0.0200 at the end).

| volume | mass | final-part SF at 250 N | thinner than 1.67 mm | infill share (2 walls) |
|---|---:|---:|---:|---:|
| 2 % | 11.9 g | 0.79 | 2.0 % | 28 % |
| 4 % | 23.8 g | 1.06 | 0.37 % | 44 % |
| 6 % | 35.6 g | 1.43 | 0.14 % | 49 % |
| 8 % | 47.5 g | 1.65 | 0.07 % | 55 % |
| 12 % | 71.2 g | 1.92 | 0.08 % | 63 % |

Found: the minimum-thickness tolerance is averaged over the whole envelope,
so it allows more thin material per gram at low volume (open).

## Faster generation, and the safety factor away from supports (2026-11-26 to 11-28)

**Speed** (docs/SPEEDUP_OPTIONS.md has the full benchmark). New defaults for
generated parts, each checked against criteria fixed beforehand (compliance,
final-part safety factor, thin surface, one piece, volume):

- coarse-to-fine: 1 mm voxels up to beta = 8, then the fine grid; for parts
  of at least 300 K design voxels;
- adaptive projection steps: only with a minimum thickness, see below;
- looser solves (1e-3) while the design forms;
- stop on a 0.1 % plateau.

Result on the 3D bracket: x4.06 at 12 % (9 min -> 2.2 min), x3.79 at 4 %.
Warm start from an earlier design is a CLI option (`--warm-start`).
`test_speed` and `test_warm_start` are new.

Two problems surfaced in the full test suite (`test_connectivity`, quad
sample) and were fixed:

- **Floating-material removal right after the last projection step** cut a
  load path (compliance x3e5 for a few iterations; final part +11 %). The
  design was not crisp yet, and a strut joined only through grey voxels
  counted as floating. Removal now starts after 10 iterations at the final
  stage, and no plateau stop happens within 5 iterations of a removal.
- **Adaptive projection steps without a minimum thickness** froze a one-voxel
  diagonal link: a motor mount ended up attached by edges only. Adaptive
  steps are therefore on only when a minimum thickness is set (the default
  for new setups).

**Safety factor away from supports and loads** (THEORY 12.6,
`test_stress_away`). The peak stress behind every safety factor of the 3D
bracket studies was on the M4 hole wall, which the support holds rigidly: a
singularity of the model. The old "outside keep-solid" column was
contaminated too, because hole voxels partly filled by the exact hole surface
are not feature voxels. The headline safety factor now leaves out voxels
next to held or loaded nodes (plus one voxel around them); the full peak is
still printed. `topopt_cli check <setup> <part.stl> <result.bin>` re-analyses
an exported part.

**Also new:**

- print orientation in the CLI and app reports (THEORY 17.19);
- a "PLA (FDM, across layers)" material (yield 25 MPa);
- `--cam yaw pitch` for screenshots.
