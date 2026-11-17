# Plan: 3D topology optimization desktop app

Status: written before any code. You approved proceeding without a review
(asked 2026-11-13, before you went to bed), so milestones 1–2 follow this plan.
Anything marked **DECISION** is a choice I made that you may want to overrule.

Units everywhere: mm, N, MPa (so energy/compliance is N·mm = mJ).

## Deviations from this plan (added after milestones 1–2)

The text below is the plan as written before coding. What changed, and why:

1. **Precision (§3, §4).** Pure float32 with double dot products failed the
   Timoshenko and direct-solve tests (the "known risk" in §3 materialised).
   The solver is now mixed precision: CG vectors in double, multigrid in
   float32. Details and the failing numbers: THEORY.md §3.5. This departs from
   the prompt's "float32 storage"; a pure-float32 solver is not accurate enough
   for slender structures.
2. **VRAM (§4).** Because of 1. and because load/displacement vectors are kept
   on the GPU per load case, memory is higher than the table below: measured
   449 MB of buffers at 2.1 M voxels with one load case (+ ~100 MB per extra
   load case). Still far under 4 GB. Measured figures: MILESTONES.md.
3. **Default optimizer (§5).** MMA, not OC: OC does not settle once the
   Heaviside projection is sharp (THEORY.md §6.4). MMA's per-variable loops are
   multithreaded on the CPU.
4. **Stopping (§5).** The design-change criterion is evaluated on the physical
   density rather than the raw design variable (THEORY.md §6.3).
5. **CUDA build.** Kernels are compiled for the GPU's native architecture
   because the installed driver is older than the toolkit (BUILDING.md).
6. **Tests.** An in-repo header replaced a test framework; the FD gradient test
   became a step-size study after the single-step version proved inconclusive.
7. **Dependencies (milestone 3).** `glad` was added as the OpenGL loader (small,
   not listed in the prompt). vcpkg uses the release-only triplet to keep
   OpenCASCADE's build time and disk use down.
8. **Voxelizer.** Signed ray crossings with a 3-direction majority vote (the
   prompt's "robust ray parity" option), not the generalized winding number.
9. **Isosurface (milestone 5).** Marching *tetrahedra* (6 per cell) instead of
   marching cubes: no ambiguous cases, watertight by construction, and no
   256-entry table to get wrong; about twice the triangles (THEORY.md 9.1).
11. **Stress constraint (milestone 6).** Formulation: compliance objective with
    a volume constraint plus one p-norm stress constraint per load case (the
    alternative "minimise mass subject to stress" is not implemented). The
    normalization update is damped after continuation, and keep-solid voxels
    are excluded from the constraint (THEORY.md 11.3, 11.5).
12. **Final-part analysis (after milestone 6).** The safety factor shown is no
    longer the raw voxel maximum but the surface peak of a partial-volume model
    of the exported part, and the export follows the original CAD surfaces
    (THEORY.md section 12). Not in the prompt; added because the raw voxel
    stress at a hole was measured to be wrong by -25 % to +14 % with no
    convergence.
10. **Stress reporting.** Besides the maximum von Mises stress the 99.9th
    percentile is reported, because the maximum usually sits on one voxel at a
    singular point. The safety factor uses the maximum (conservative).

## 0. Machine findings

- `nvidia-smi` reports **RTX 3050 6GB Laptop GPU, 6144 MiB**, not 4 GB. The
  design still targets a 4 GB budget as the prompt says; it has a lot of headroom.
- No C++ toolchain was installed. Installed (with your approval): VS 2022 Build
  Tools (MSVC, bundled CMake + Ninja), CUDA Toolkit 13.5, vcpkg at `C:\vcpkg`.

## 1. Architecture

```
            +-------------------+     +------------------+
 app (GUI)  |  topopt_app       |     |  topopt_cli      |  headless, used by
 M3-M5      |  ImGui/GLFW/GL    |     |  project.json    |  all tests/benchmarks
            +---------+---------+     +--------+---------+
                      |                        |
            +---------v------------------------v---------+
            |  topopt_core  (C++20, CPU)                 |
            |  grid, element, problem, optimizer loop,   |
            |  OC, MMA, filter/projection reference,     |
            |  Eigen reference FE, IO, voxelizer, mesh   |
            +---------+----------------------------------+
                      |  raw device pointers, C-style API
            +---------v----------------------------------+
            |  topopt_gpu  (CUDA kernels, .cu)           |
            |  K·u, Chebyshev, restrict/prolong, dots,   |
            |  filter, projection, element energies      |
            +--------------------------------------------+
```

Only kernels live in `.cu` files. All orchestration (multigrid, PCG, optimizer)
is ordinary C++ compiled by MSVC and calls the kernels through a thin API. That
keeps nvcc compile surface small and lets Eigen/JSON stay out of CUDA code.

### Module layout

```
CMakeLists.txt, CMakePresets.json, vcpkg.json
docs/        PLAN.md, THEORY.md (derivations), MILESTONES.md (results per milestone)
src/core/    grid.h            Grid dims, indexing, voxel size
             element.h/.cpp    KE0 (24x24), B matrix, constitutive D
             ref_fe.h/.cpp     Eigen sparse assembly + direct solve (double) — tests + coarsest MG level
             problem.h         BCs, load cases, passive regions, material
             filter_ref.cpp    CPU double filter/projection (reference for FD tests)
             oc.cpp, mma.cpp   optimizers (CPU)
             optimize.cpp      main loop, continuation, stopping, InitialDensitySource hook
             project_io.cpp    JSON + binary density (M2 minimal, M5 full)
src/gpu/     device.h/.cpp     RAII device buffers, memory accounting
             kernels.cu/.h     all CUDA kernels
             mg.cpp            level hierarchy, V-cycle
             pcg.cpp           MG-preconditioned CG
             fe_gpu.cpp        solve + sensitivities for a set of load cases
src/cli/     main.cpp
src/app/     (M3+) viewer, selection, UI
tests/       one executable per validation item, run by ctest
bench/       project JSONs for cantilever / MBB / L-bracket
```

Dependencies via vcpkg: **eigen3, nlohmann-json** (M1–M2); **glfw3, imgui,
opencascade** (M3+). Tests use a 60-line in-repo check macro header rather than
a framework. CUDA comes from the NVIDIA installer. Nothing else planned.

## 2. Data structures

- **Grid**: `nx, ny, nz` elements, voxel edge `h` [mm], origin [mm].
  Element `e = ei + nx*(ej + ny*ek)`; node `n = i + (nx+1)*(j + (ny+1)*k)`;
  DOF `3n + axis`. Dimensions are padded so each is divisible by `2^(L-1)`.
- **Element class** (uint8 per voxel): `Outside` (not in the part: zero
  stiffness, removed from the system), `Design`, `Solid` (ρ=1), `Void` (ρ=0, E_min).
- **Fields per element** (float32): design `x`, filtered `x̃`, physical `x̄`,
  modulus·h `Eh`, sensitivity, 2 scratch.
- **Fields per node**: displacement etc. as interleaved xyz float32; 1 byte
  Dirichlet mask (bit per axis); 1 float inverse diagonal.
- **Load case**: sparse list of (dof, force N) + Dirichlet mask + weight.
  Supports may differ per load case, so the multigrid hierarchy is rebuilt per
  load case (masks only; cheap).
- **`real` typedef**: float by default; a CMake option `TOPOPT_DOUBLE=ON`
  builds the GPU path in double for debugging precision questions.

## 3. Solver design

- Operator: `y_n = Σ_{8 elements e around n} Eh_e · KE0[rows of n] · u_e`,
  gathered per node (no write conflicts, no colouring, no global matrix).
  One 24×24 `KE0` (unit cube, unit modulus) in constant memory; `K_e = E_e·h·KE0`.
- Dirichlet: operator is `M K M + (I − M)`; all vectors are kept zero on fixed DOFs.
- Outside-of-part voxels have exactly zero stiffness; nodes touching only such
  voxels have zero diagonal and are treated as fixed. Design voxels at ρ=0 keep
  `E_min = 1e-9·E0` as specified.
- Multigrid: geometric V-cycle, 2:1 coarsening, trilinear prolongation `P`,
  restriction `Pᵀ`, coarse operator by rediscretizing with coarse modulus = mean
  of the 8 children (identical to Galerkin `PᵀKP` for uniform material).
- Smoother: Chebyshev polynomial on the Jacobi-scaled operator. The upper
  eigenvalue bound is **rigorous and density-independent**:
  `λmax(D⁻¹K) ≤ λmax(diag(KE0)⁻¹ KE0)` (derivation in THEORY.md), so no power
  iteration is needed. A fixed-degree polynomial keeps the preconditioner
  symmetric positive definite, which CG requires.
- Coarsest level (a few thousand DOFs): sparse Cholesky on the CPU (Eigen,
  double), refactorized when densities change. **DECISION**: direct rather than
  "heavily smoothed", because high stiffness contrast makes smoothing-only
  coarse solves unreliable.
- Coarse Dirichlet masks: a coarse DOF is fixed if any of the 27 fine nodes
  around it is fixed (never under-constrains → coarse matrix never singular).
- PCG: float32 vectors, all dot products/norms accumulated in double.
  Warm start from the previous design iteration's `u` per load case. Stops on
  `‖r‖/‖f‖ ≤ rtol` (default 1e-5 — to be confirmed by measurements) and logs
  iterations + final residual, recomputing the true residual at the end.

**Known risk (stated up front):** float32 with a 1e9 stiffness contrast limits
the attainable residual. If the measured floor is too high for trustworthy
sensitivities, the fallback is the `TOPOPT_DOUBLE` build or mixed-precision
iterative refinement. Milestone 1 measures this instead of assuming.

## 4. VRAM budget

Per node: 8 vectors × 3 comps × 4 B (u, f, r, z, p, Kp, MG residual, Chebyshev
direction) = 96 B, + mask 1 B + inverse diagonal 4 B = **101 B/node**.
Per element: 7 float fields + class byte = **29 B/element**.
Coarse levels add a geometric series 1/8 + 1/64 + … ≈ **+14 %** on solver arrays.
Extra load cases store their warm-start `u` on the host (12 B/node of RAM, 0 VRAM).

| Grid (example)        | Elements | Nodes   | Node arrays | Elem arrays | Coarse levels | **Total** |
|-----------------------|---------:|--------:|------------:|------------:|--------------:|----------:|
| 160 × 80 × 80         | 1.02 M   | 1.06 M  | 107 MB      | 30 MB       | 16 MB         | **≈ 153 MB** |
| 200 × 100 × 100       | 2.00 M   | 2.06 M  | 208 MB      | 58 MB       | 31 MB         | **≈ 297 MB** |

Add roughly 300–450 MB for the CUDA context and the desktop compositor. A
matrix-free float32 solver is far below the 4 GB limit; the practical ceiling on
this GPU is run time, not memory (≈ 10 M voxels would still fit). The app and CLI
print the measured allocation (tracked allocator total + `cudaMemGetInfo`) per run.

Contrast: an assembled CSR matrix at 2 M elements needs 6.2 M rows × 81 nnz ×
(4 B value + 4 B column) ≈ 4 GB for the fine level alone — hence matrix-free.

## 5. Optimization (milestone 2)

- Chain: design `x` → density filter (cone weights, radius r_min in mm, direct
  GPU convolution, normalised over in-part voxels) → `x̃` → smoothed Heaviside
  (tanh form, η = 0.5, β doubling 1 → 32) → `x̄` → SIMP `E = E_min + x̄ᵖ(E0 − E_min)`,
  p continuation 1 → 3. Sensitivities go back through the exact transpose chain.
- Passive voxels: `x` is frozen at 1/0 so neighbours feel them through the
  filter, and `x̄` is overridden to exactly 1/0.
- OC (GPU, bisection on the Lagrange multiplier with the filter+projection
  inside the loop so the volume constraint is met exactly) and MMA (CPU,
  Svanberg 1987 with the standard primal-dual interior-point subproblem solver;
  general `m` constraints so the phase-2 stress constraint drops in).
- Stop: max |Δx| < tol, relative objective change over a window, or max iterations
  — only once continuation has finished.
- `InitialDensitySource` interface (uniform = volume fraction by default) is the
  ML warm-start hook; nothing else is built for it.

## 6. Validation plan (each an automated ctest with a stated tolerance)

| # | Test | Reference | Tolerance (set before running) |
|---|------|-----------|--------------------------------|
| 1 | Element patch: rigid-body modes, constant-strain states | exact | 1e-12 (double) |
| 2 | Mesh patch: uniaxial tension block, roller BCs | exact linear field | 1e-9 CPU double; 1e-4 GPU float |
| 3 | Cantilever tip deflection, 4 mesh levels | Timoshenko beam | finest mesh within 2 %, error decreasing monotonically |
| 4 | MG-PCG vs Eigen direct, heterogeneous density | direct solve | rel. L2 error 1e-4 moderate contrast; high contrast reported, compliance within 1e-3 |
| 5 | FD check of compliance gradient through filter+projection | central differences, CPU double | 1e-5 relative; GPU gradient vs CPU gradient 1e-3 |
| 6 | 3D cantilever + MBB | top3d (Liu & Tovar 2014) | see note |

Note on #6: I will not quote a published compliance number from memory. The
plan is to run an independent line-by-line Python transcription of the published
top3d algorithm on the same problem and compare final compliance (target: within
2 %) and topology. If that is not achieved, the write-up will say exactly
what was and was not validated.

Limits known in advance: a voxel grid cannot do the *irregular-mesh* patch test,
so #2 is the regular-mesh version only. Stair-stepped boundaries make stresses
at curved surfaces mesh-dependent (matters for milestone 5–6).

## 7. Milestones

As in the prompt: (1) grid + element + MG-PCG + tests, (2) filter, projection,
OC/MMA, load cases, benchmarks, CLI, (3) import, voxelization, viewer,
(4) selection, BCs, live run, (5) stress check, export, verification, project
files, (6) stress-constrained optimization. One local git commit per milestone;
results, timings and limitations are appended to `docs/MILESTONES.md`.
