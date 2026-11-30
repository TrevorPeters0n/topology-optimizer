# Topology Optimizer

A Windows desktop program (plus a command-line tool) that designs
3D-printable mechanical parts. You describe what the part must connect
(bolt holes, plates), the loads it must carry and the space it must stay out
of. The program then finds the lightest shape that does the job, using
finite-element analysis and gradient-based topology optimization on an
NVIDIA graphics card. It exports a smooth STL and checks the final part:
stresses, safety factor for each print orientation, deflection, wall
thickness and overhangs.

![Generated NEMA 17 motor mount with its results](docs/tutorial/img/final_results.png)

## Trying it out

You need:
- Windows 10 or 11, 64-bit;
- an NVIDIA GeForce RTX graphics card with a recent driver (CUDA 13,
  driver 580 or newer).

If a ready-made download is listed under **Releases** (right-hand side of
the GitHub page), unzip it anywhere and run `TopologyOptimizer.exe`. Then
follow [docs/TUTORIAL.md](docs/TUTORIAL.md), which designs a motor mount
step by step. The `samples` folder has ready-made setups to open.

## Building from source

This needs Visual Studio 2022 Build Tools, the CUDA Toolkit and vcpkg; the
first build compiles OpenCASCADE (about 30 minutes). See
[docs/BUILDING.md](docs/BUILDING.md).

## Documentation

| | |
|---|---|
| [docs/TUTORIAL.md](docs/TUTORIAL.md) | step-by-step guide to the app |
| [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) | how it works, in plain terms and in depth |
| [docs/THEORY.md](docs/THEORY.md) | the equations and methods |
| [docs/LLM_MANUAL.md](docs/LLM_MANUAL.md) | command-line and file reference (written for AI agents) |
| [docs/MILESTONES.md](docs/MILESTONES.md) | validation results and timings |

The results are engineering estimates from a linear-elastic model with
typical material values. Check critical parts yourself, and test printed
parts before trusting them with anything that matters.
