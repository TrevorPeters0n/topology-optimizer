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

## Example: NEMA 17 motor mount

The tutorial's part ([samples/nema17_motor_mount.generate.json](samples/nema17_motor_mount.generate.json)):
a bracket that holds a NEMA 17 stepper motor on a 2020 aluminium
extrusion, with a cable-tie anchor. It is printed in PETG (E = 2100 MPa,
yield 22 MPa) and has two load cases:
- **Belt tension**: the belt pulls on the motor shaft.
- **Fast move**: the motor's inertia during a quick move.

The motor may move at most 0.05 mm along the belt. The program used 30 % of
the available space and kept every wall at least 2 mm thick.

| von Mises stress (Belt tension) | displacement (Belt tension) |
|---|---|
| ![von Mises stress of the motor mount](docs/tutorial/img/final_stress.png) | ![displacement of the motor mount](docs/tutorial/img/final_disp.png) |

Red is the most stressed (left) or the largest movement (right). The
struts that carry the belt pull into the screw seats. The motor plate
moves the most and the clamped base hardly moves.

Results for the exported part, analysed again on its smooth surface:

| load case | peak von Mises [MPa] | safety factor (yield / peak) | largest displacement [mm] |
|---|---:|---:|---:|
| Belt tension | 2.53 | 8.7 | 0.063 |
| Fast move | 1.09 | 20.2 | 0.057 |

| deflection check | limit | optimized design | exported part |
|---|---:|---:|---:|
| motor screws along the belt (Belt tension) | 0.05 mm | 0.032 mm | 0.031 mm |

The part weighs 25 g solid. A few notes on these numbers:
- The safety factors leave out the spots right at the bolts and supports.
  There, the model's perfectly rigid hold creates an artificial stress peak
  (3.8 MPa).
- The largest displacements come from the voxel model of the design, before
  the export.
- How the numbers are worked out, with the hand checks behind them:
  [docs/TUTORIAL.md](docs/TUTORIAL.md) section 17 and
  [docs/THEORY.md](docs/THEORY.md) section 12.

## Trying it out

You need:
- Windows 10 or 11, 64-bit;
- an NVIDIA GeForce RTX graphics card, RTX 20 series or newer, with a
  current driver (CUDA 13, driver 580 or newer). Without one, the app opens
  and lets you set up parts, but it can't optimize; it tells you why under
  "Ready to run?".

1. On the GitHub page, open **Releases** (right-hand side) and download
   `TopologyOptimizer-...-win64.zip`.
2. Unzip it anywhere and run `TopologyOptimizer.exe`. Nothing is installed.
   If Windows SmartScreen warns about an unknown publisher, choose **More
   info** > **Run anyway**.
3. Follow [docs/TUTORIAL.md](docs/TUTORIAL.md). It designs the motor mount
   above step by step: about 45 minutes, of which the calculation takes
   about 5 on a laptop GPU (RTX 3050). Or open a ready
   setup from the `samples` folder ("Project file (save / open)") and press
   **Generate part**.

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
