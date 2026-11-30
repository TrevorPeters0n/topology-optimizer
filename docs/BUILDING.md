# Building and running

## Toolchain on this machine

| Tool | Where | How it got there |
|------|-------|------------------|
| MSVC 19.44 (VS 2022 Build Tools 17.14, C++ workload, Windows SDK 10.0.26100) | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` | winget `Microsoft.VisualStudio.2022.BuildTools` |
| CMake 3.31 + Ninja | bundled with the Build Tools (on PATH after `vcvars64.bat`) | part of the C++ workload |
| CUDA Toolkit 13.5 | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5` | winget `Nvidia.CUDA` |
| vcpkg | `C:\vcpkg` (shallow clone) | `git clone` + `bootstrap-vcpkg.bat` |
| Python venv (reference script only) | `validation\.venv` (numpy, scipy) | `python -m venv` |

Dependencies from vcpkg (manifest `vcpkg.json`, triplet `x64-windows-release`,
installed into `build\vcpkg_installed_m3`): `eigen3`, `nlohmann-json`, `glfw3`,
`glad`, `imgui` (GLFW + OpenGL3 backends) and, through the default manifest
feature `step`, `opencascade` 8.0.1 for STEP import.

OpenCASCADE is the heavy one: about 30 minutes to compile here. vcpkg keeps a
binary cache, so it is only compiled once. The release-only triplet halves the
build time and disk use (no debug libraries), and `--clean-after-build` removes
the build tree afterwards. Without OpenCASCADE the project still builds, with
STL import only; without GLFW/glad/ImGui the viewer is skipped.

## Build

```bat
build.bat
```

Configures (Ninja, Release) into `build\` and builds everything. Extra
arguments are passed to the CMake configure step, e.g. `build.bat -DTOPOPT_DOUBLE=ON`
for a double-precision GPU build (debugging aid, doubles VRAM).

If CMake finds no CUDA compiler it still builds the CPU library and the
CPU-only tests, and prints a warning.

Note: `vcvars64.bat` sets `VCPKG_ROOT` to the vcpkg copy bundled with Visual
Studio, which refuses manifests without a baseline. `build.bat` overrides it
with `C:\vcpkg` (set `TOPOPT_VCPKG` to use another clone).

## Tests

```bat
test.bat
```

runs all fourteen through ctest (about 14 minutes; `test.bat -R test_patch` runs
one). `ctest` itself is only on PATH inside the Visual Studio environment,
which `test.bat` sets up. A single test executable can also be run directly,
e.g. `build\test_cantilever.exe`; each prints what it compared, the reference,
the error and the tolerance.

The driver on this machine supports CUDA 13.3 and the toolkit is 13.5, so the
kernels are compiled for the GPU's native architecture (`TOPOPT_CUDA_ARCH=86`
in CMake). On a different GPU generation pass e.g. `build.bat -DTOPOPT_CUDA_ARCH=89`.

| Test | Validates |
|------|-----------|
| `test_patch` | hex element: rigid modes, constant strain, uniaxial patch (CPU + GPU) |
| `test_cantilever` | tip deflection vs Timoshenko, mesh convergence table |
| `test_mgpcg` | GPU multigrid-PCG vs Eigen sparse direct solve |
| `test_gradient` | sensitivities vs finite differences through filter + projection; GPU vs CPU |
| `test_mma` | MMA on problems with checkable optima (CPU only) |
| `test_topopt` | cantilever + MBB against the independent Python reference |
| `test_voxelize` | STL read/write, voxelizer on box, sphere, leaky sphere, overlapping shells, thin plate (CPU only) |
| `test_step` | STEP import: faces, watertightness, units, volume (CPU only, needs OpenCASCADE) |
| `test_import_solve` | imported shape -> voxels -> GPU solve vs direct solve |
| `test_isosurface` | isosurface: closed, oriented, volume/area, Taubin smoothing, round trip (CPU only) |
| `test_stress` | von Mises vs uniaxial and beam theory, analysis, optimize -> export -> verify |
| `test_surface_stress` | plate with hole vs the exact solution: partial-volume model + surface extrapolation; export reproduces a round hole |
| `test_stress_opt` | stress-constraint gradient vs finite differences, GPU vs CPU, L-bracket benchmark |
| `test_setup` | face grouping, picking, face selections -> supports/forces/regions on voxels, project file, optimization from selections |

Regenerating the benchmark reference (about 10 minutes):

```bat
cd validation
.venv\Scripts\python top3d_port.py cantilever
.venv\Scripts\python top3d_port.py mbb
```

## App

```bat
build\make_samples samples
build\topopt_app
build\topopt_app --project samples\l_bracket.topopt.json
```

`make_samples` writes an L-bracket with bolt holes as STEP and STL plus a
ready-made project (supports in the two base holes, forces on the upright
hole in two load cases, keep-solid rings).

Workflow in the app: load geometry; click a face (Ctrl+click for several);
add it as a support, a force, or a keep-solid/keep-void region for the load
case marked with the dot; pick the voxel size; press Run. Left drag orbits,
right or middle drag pans, the wheel zooms.

Scripted checks without a person (used to verify the app):

```bat
build\topopt_app --project samples\l_bracket.topopt.json --run --shot-iter 60 --screenshot out\run.ppm
build\topopt_app --open samples\l_bracket.step --click 620 330 --ctrl-click 900 760 --screenshot out\pick.ppm
```

`--click` / `--ctrl-click` take framebuffer pixel positions and go through the
same picking code as the mouse. Further script options: `--result-view
density|stress|disp|sf`, `--export <file.stl>`, `--save-project <file>`,
`--size <w> <h>`.

A project saved from the app is two files: `name.topopt.json` (setup) and, if
there is a result, `name.topopt.json.result.bin` (density fields). Opening the
project restores the result and re-runs only the stress analysis.

## CLI

```bat
build\topopt_cli info
build\topopt_cli bench cantilever 60 4 20 --top3d --out out\cantilever
build\topopt_cli bench cantilever 160 40 80 --out out\big
build\topopt_cli run bench\cantilever_pla.json --out out\pla
build\topopt_cli solve 208 104 104
build\topopt_cli voxelize samples\l_bracket.step --h 0.5
build\topopt_cli isosurface out\bracket\density.bin --out out\bracket\surface.stl
build\topopt_cli run-setup samples\l_bracket.topopt.json --out out\bracket --export out\bracket\part.stl
```

Every optimization run ends with the stress check (per load case: compliance,
maximum and 99.9th-percentile von Mises stress, safety factor, largest
displacement; a warning when the safety factor is below `--min-sf`, default 2).
`--export <file.stl>` writes the smoothed surface and runs the verification
step; `--smooth <n>` sets the Taubin passes (default 10).
`--stress-limit <MPa>` adds the stress constraint (one per load case, MMA);
the run first reports the peak stress of the fully solid part, which is the
lowest limit that can be met, and ends with whether the limit was met.

```bat
build\topopt_cli bench lbracket 96 8 96 --stress-limit 4.9 --out out\lbracket
build\topopt_cli run-setup samples\l_bracket.topopt.json --stress-limit 36 --export out\bracket.stl
```

`--min-volume` changes the goal to the lightest part that meets the limits
(THEORY section 13): give `--stress-limit` and/or `--compliance-limit <N mm>`
(per load case). `--partial-volume` (run-setup) models the part's own boundary
with partial-volume voxels inside the optimizer (THEORY section 14).
`--mma-cpu` runs the MMA update on the CPU reference implementation instead of
the GPU. `--penal-start <p>` and `--move <m>` override the SIMP continuation
start and the MMA move limit (minimum volume caps the move limit at 0.05).
Every run first checks the supports of every load case and prints a warning
naming any rigid-body motion they leave free (THEORY section 15).

```bat
build\topopt_cli bench lbracket 96 8 96 --min-volume --stress-limit 7 --out out\lightest
build\topopt_cli run-setup samples\l_bracket.topopt.json --min-volume --stress-limit 20 --partial-volume
```


`--out` writes `density.bin` (physical density, format in `src/core/project_io.h`),
`history.csv` and `summary.json`. The project file format is documented at the
top of `src/core/project_io.h`.

## Installing the desktop app

```powershell
.\package.ps1            # after build.bat; -Build builds first
.\package.ps1 -Uninstall
```

Copies the windowed program `TopologyOptimizer.exe` (the same app as
`topopt_app.exe`, built without a console window), the console app and CLI,
the vcpkg/OpenCASCADE DLLs, the MSVC runtime, the samples and these docs to
`%LOCALAPPDATA%\Programs\Topology Optimizer` (per user, no administrator
rights), and puts a "Topology Optimizer" shortcut on the Desktop and in the
Start menu. Run it again after rebuilding to update the installed copy (close
the app first). The CUDA runtime is linked statically; the NVIDIA driver is the
only other requirement. The icon is drawn by `tools/make_icon.py`.

### A zip to share (GitHub release)

```powershell
.\package.ps1 -Zip
```

Builds in `build-release\` with GPU code for compute capability 7.5, 8.6 and
12.0 (`TOPOPT_CUDA_ARCH=75-real;86-real;120`, passed through the environment
because cmd splits a `;` argument). That covers RTX 20, 30, 40 (8.6 code runs
on 8.9) and 50, plus PTX for later GPUs. It then writes
`dist\TopologyOptimizer-<commit>-win64.zip` (about 33 MB: programs, DLLs,
runtime, samples, docs, `READ ME FIRST.txt`). It installs nothing. The
everyday build stays at 8.6 only: three architectures triple the kernel
compile time.

To publish it: on GitHub, **Releases** > **Draft a new release**, a tag such
as `v0.1`, then drag the zip into the assets box.

At start-up the app and the CLI run a test kernel (`gpu::gpuProblem`). With
no NVIDIA driver or GPU, a driver older than CUDA 13, or a GPU this build has
no code for, they say so instead of failing at the first solve. The app shows
it as the first card under "Ready to run?" and blocks the run. The CLI exits
with code 2. Check: `test_gpu_check` (a kernel built only for 7.5, which an
8.x GPU cannot run), and `CUDA_VISIBLE_DEVICES=-1 build\topopt_cli.exe info`
for the no-GPU message.

## Generating a part

In the app: "Generate a part" (or "Example: wall bracket") on the welcome
screen. From the command line:

```bat
build\topopt_cli generate --example out\my_part.generate.json
build\topopt_cli generate samples\wall_bracket.generate.json --export out\wall_bracket.stl
build\topopt_cli generate samples\motor_arm.generate.json --export out\motor_arm.stl
build\topopt_cli generate samples\quad_free.generate.json --export out\quad_free.stl
build\topopt_cli generate samples\wall_bracket_light.generate.json --export out\wall_bracket_light.stl
build\topopt_cli generate samples\quad_plate.generate.json --export out\quad_plate.stl
build\topopt_cli generate --quad out\my_quad.generate.json --motors 4 --wheelbase 250
build\topopt_cli generate samples\quad_250.generate.json --export out\quad_250.stl
```

Shape rules (`shape_rules` in the file, step 2 in the app): mirror planes,
N-fold rotational symmetry, flat plate (2.5D). Printable without supports:
`"overhang_dir": 0..5` (+X, -X, +Y, -Y, +Z, -Z) in the settings, e.g.
`samples/wall_bracket_printable.generate.json`.

Deflection limits (`deflection_limits` in the file, or "deflection limit" on a
feature in the app) bound how far a feature may move; "stiffest part" can take
a budget in grams (`mass_budget_g`).

A load case without supports is a free body (a part in flight): its masses'
inertia balances the loads, and deflections are measured relative to the
reference feature (`reference_feature` in the file, -1 = the one with the most
mass).

Loads on a feature: a force (N), a torque (N mm), and masses (g, with the
offset of their centre); each load case has a g-load (default 0 0 -1, one g
down) that pushes the masses. `samples/motor_arm.generate.json` uses all
three.

Options: `--h <mm>` voxel size, `--upsample <n>` export resolution (voxel
size / n, default 2), `--smooth <n>` smoothing passes, plus the run options
above (`--stress-limit`, `--min-volume`, `--max-iter`, ...). The app's
scripted mode accepts `--generate-example`.

