# Building and running

## Toolchain on this machine

| Tool | Where | How it got there |
|------|-------|------------------|
| MSVC 19.44 (VS 2022 Build Tools 17.14, C++ workload, Windows SDK 10.0.26100) | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` | winget `Microsoft.VisualStudio.2022.BuildTools` |
| CMake 3.31 + Ninja | bundled with the Build Tools (on PATH after `vcvars64.bat`) | part of the C++ workload |
| CUDA Toolkit 13.5 | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5` | winget `Nvidia.CUDA` |
| vcpkg | `C:\vcpkg` (shallow clone) | `git clone` + `bootstrap-vcpkg.bat` |
| Python venv (reference script only) | `validation\.venv` (numpy, scipy) | `python -m venv` |

Dependencies from vcpkg (manifest `vcpkg.json`, installed into `build\vcpkg_installed`):
`eigen3`, `nlohmann-json`.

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

runs all six through ctest (about 4.5 minutes; `test.bat -R test_patch` runs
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

Regenerating the benchmark reference (about 10 minutes):

```bat
cd validation
.venv\Scripts\python top3d_port.py cantilever
.venv\Scripts\python top3d_port.py mbb
```

## CLI

```bat
build\topopt_cli info
build\topopt_cli bench cantilever 60 4 20 --top3d --out out\cantilever
build\topopt_cli bench cantilever 160 40 80 --out out\big
build\topopt_cli run bench\cantilever_pla.json --out out\pla
build\topopt_cli solve 200 100 100
```

`--out` writes `density.bin` (physical density, format in `src/core/project_io.h`),
`history.csv` and `summary.json`. The project file format is documented at the
top of `src/core/project_io.h`.
