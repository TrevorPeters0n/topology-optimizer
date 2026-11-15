# Prompt for Fable: 3D Topology Optimization Desktop App

## Who I am and what I want

I'm a mechanical engineering student. I want to build a personal 3D topology optimization tool that is as **physically correct** as I can make it. I'll use it to design parts I 3D print (FDM and resin): I import a part's allowed design space, click to place supports and loads, and get back a printable STL that uses much less material while staying stiff and strong.

This is a personal tool. Correctness and validation matter more than polish. Write the code so I can understand the method too: document the math in `docs/THEORY.md` (derivations, not just formulas).

## Target platform (hard constraints)

- Windows 10/11 laptop, NVIDIA RTX 3050 Ti Laptop GPU with **4 GB VRAM**
- C++20, CMake, MSVC, CUDA for the solver
- UI: Dear ImGui + GLFW + OpenGL
- STEP import via OpenCASCADE (OCCT); STL import (ASCII and binary)
- Use vcpkg for dependencies. Ask me before adding any other large dependency.

The 4 GB VRAM limit drives the solver design. **Do not assemble a global stiffness matrix.** Use a matrix-free solver on a structured voxel grid. Target 1–2 million voxels on this GPU. Report the memory used per run.

## Units

mm, N, MPa throughout. Show units in every UI field and report.

## Core method

**Objective (phase 1):** minimize the weighted sum of compliances over all load cases, subject to a volume fraction limit:

  minimize  Σ wᵢ · fᵢᵀuᵢ   subject to  V(ρ)/V₀ ≤ v*,  0 ≤ ρ ≤ 1

**Discretization**
- Voxelize the imported design space into a uniform grid. Use generalized winding number or robust ray parity so slightly non-watertight STLs still work.
- 8-node trilinear hexahedral elements, one precomputed 24×24 element stiffness matrix KE for an isotropic linear-elastic material.
- SIMP interpolation: E(ρ) = E_min + ρᵖ(E₀ − E_min), with E_min = 1e-9·E₀ and continuation on p from 1 to 3.

**Regularization**
- Density filter with radius r_min, in mm, user-set. It defines the minimum feature size. Implement it as a separable or sparse convolution on the GPU.
- Smoothed Heaviside projection with β continuation, so the final design is nearly 0/1.
- Keep the sensitivities consistent through the filter and projection chain (chain rule).

**Solver**
- Matrix-free preconditioned conjugate gradient on the GPU. Precondition with a geometric multigrid V-cycle: Jacobi or Chebyshev smoothing, coarse levels by rediscretizing the coarsened density, and a direct or heavily smoothed coarsest solve.
- float32 storage, with double precision for dot products and reductions.
- Warm-start each solve from the previous iteration's displacement.
- Configurable relative tolerance. Log the iteration count and residual.

**Optimizer**
- Implement the Method of Moving Asymptotes (MMA, Svanberg 1987 / GCMMA). The stress constraint in phase 2 needs it.
- Also implement Optimality Criteria (OC) as a simpler fallback for compliance-only runs.
- Stop on the change in design variables, the objective plateau, or the maximum iteration count.

**Boundary conditions and regions**
- Fixed supports: all directions, or individual axes, applied to the nodes on selected faces.
- Forces: vector or magnitude plus direction, total N distributed over the selected face area. Pressure is optional.
- Keep-solid regions (ρ = 1), such as bolt-hole rings and load pads, and keep-void regions (ρ = 0), such as clearance zones.
- Multiple load cases, each with its own forces and supports and a weight.

## Stress (two phases)

**Phase 1, required:** a post-optimization stress check. Compute von Mises stress at element centroids on the final design for every load case. Report max stress, safety factor against the material yield, and max displacement, and show a stress heatmap overlay. Warn clearly when the safety factor is below a user threshold.

**Phase 2, after phase 1 is validated:** an optional stress constraint during optimization. Use qp-relaxation or a ρ^q stress interpolation to avoid singularities, p-norm aggregation of von Mises stress (with adaptive normalization), and adjoint sensitivities. Validate it on the L-bracket benchmark (re-entrant corner).

## Materials

Built-in editable library with E, ν, and yield strength for PLA, PETG, ABS, standard resin, tough resin, and 6061-T6 aluminum. Assume isotropic material and 100% infill. Ignore FDM print direction and overhangs.

## App workflow (UI)

1. Import STL or STEP. Show the part in a 3D viewer (orbit, pan, zoom).
2. Click to select faces. For STEP, use the B-rep faces. For STL, group triangles into faces with a normal-angle threshold region grow. Selected faces are highlighted.
3. Assign supports, forces, keep-solid and keep-void regions to the selected faces. Show force arrows and support glyphs.
4. Manage load cases (add, rename, weight, toggle).
5. Set the voxel size (show the estimated voxel count and VRAM before running), volume fraction, filter radius, material, and optimizer.
6. Run, with live preview: show the density isosurface updating every N iterations, plus plots of the objective and volume history. Support pause, resume, and stop.
7. Results: stress heatmap, displacement magnitude, safety factor per load case.
8. Export: marching cubes on the filtered density at a threshold, Taubin smoothing (volume preserving), watertight STL. Then a **verification step**: re-voxelize the exported mesh, re-run FEA for every load case, and report the change in compliance, max stress, and mass versus the optimized field.
9. Save and load the project as JSON (geometry path, BCs, load cases, settings) plus the density field in a binary file.

Also add a headless CLI mode that runs a project JSON file. All benchmarks and tests use it.

## Validation (mandatory: do not skip or fake)

Each item must have an automated test with a stated tolerance:

- Patch test on the hex element.
- Cantilever beam tip deflection versus Timoshenko beam theory. Show a mesh convergence table.
- Finite-difference gradient check of the compliance sensitivities, and later of the stress sensitivities, through the full filter and projection chain.
- Multigrid-PCG solution matches a reference direct solve (Eigen sparse, CPU) on a small mesh.
- 3D cantilever and MBB benchmarks, with results qualitatively and quantitatively consistent with published top3d (Liu & Tovar 2014) results.
- Phase 2: L-bracket stress-constrained benchmark.

Where a result can't be validated, say so explicitly. Never tune constants just to make a test pass without explaining why.

## Future hook (do not implement yet)

Design the optimizer so the initial density field can come from an external source. Later I may add an ML surrogate that predicts a warm-start layout, running locally on this GPU. Leave a clean interface for it, nothing more.

## How to work

- Start with a written plan: architecture, module layout, data structures, and VRAM budget math for 1M and 2M voxels. Let me review it before writing code.
- Build in milestones. Finish each one, with passing tests, before starting the next:
  1. Voxel grid + hex element + matrix-free MG-PCG solver + validation tests (headless)
  2. Filter, projection, OC/MMA, compliance minimization, multiple load cases, benchmarks (headless CLI)
  3. STL/STEP import, voxelization, 3D viewer
  4. Face selection, BCs, load cases, keep regions, run with live preview
  5. Stress post-check, result views, marching-cubes export, verification step, project save/load
  6. Stress-constrained optimization (phase 2)
- After each milestone, summarize what works, the test results, run times on my GPU, and known limitations.
- Ask me when a design decision is genuinely mine to make. Otherwise choose sensibly and note it.
