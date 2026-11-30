# 3D bracket at 2, 4, 6, 8 % volume (and 12 % for reference)

Run on 2026-11-25. Same part and loads as [the full 3D test](bracket-3d-test.md):
four M4 wall bolts, an M6 hanger with 250 N straight down, an M5 mount on a
(1, 1, 1) axis with 150 N + 1.5 N m along its axis, a 16 mm pipe to avoid, PLA,
2 mm minimum member thickness (0.667 mm voxels, 2.06 M voxels). Only the
volume limit changes. Everything below comes from the program's own output
(`topopt_cli generate`), the app's screenshots and scripted measurements of
the exported STL files.

**"Volume" here is not infill.** It is how much of the design envelope
(the box the part may occupy: 75 x 85 x 96 mm, minus the pipe and the holes' bolt paths) is filled by the part.
The optimizer treats the material it places as solid PLA. Infill is
discussed in section 5.

## STL files (open these in your slicer)

| volume | file | mass (solid PLA) | triangles |
|---|---|---:|---:|
| 2 % | [stl/bracket_3d_vf2.stl](stl/bracket_3d_vf2.stl) | 11.9 g | 0.70 M (35 MB) |
| 4 % | [stl/bracket_3d_vf4.stl](stl/bracket_3d_vf4.stl) | 23.8 g | 1.01 M (51 MB) |
| 6 % | [stl/bracket_3d_vf6.stl](stl/bracket_3d_vf6.stl) | 35.6 g | 1.34 M (67 MB) |
| 8 % | [stl/bracket_3d_vf8.stl](stl/bracket_3d_vf8.stl) | 47.5 g | 1.56 M (78 MB) |
| 12 % | [stl/bracket_3d_vf12.stl](stl/bracket_3d_vf12.stl) | 71.2 g | 1.84 M (92 MB) |

Units are millimetres; the wall face is the plane x = 0. The files are in
`docs/progress/stl/` and are not committed: `*.stl` is git-ignored, and the
five files total 320 MB. Every one is a single watertight piece.

![all five](img/vf_compare.png)

## 1. A problem found first: low volumes diverged

The first 2 % run was unstable. The optimizer starts from a uniform grey
design that meets the volume limit, which at 2 % means a density of 0.015
everywhere. That is so thin that one optimizer step can remove a whole load
path. Within four iterations the compliance (the inverse of stiffness) rose
600x, and the volume then jumped to 18 %, nine times the limit. A smaller step
limit (0.05) did not fix it: the compliance still jumped 4x and the volume
overshot to 3 %.

Fix (THEORY 17.18): **volume continuation.** Runs below 12 % now start at
12 %, a value that converges cleanly, and lower the limit geometrically to the
target over the first 40 iterations, while the material penalty ramps up. The
members thin out instead of vanishing. With it, all four runs converged
smoothly to exactly their volume (0.0200 / 0.0400 / 0.0600 / 0.0800). The
pass/fail criteria were fixed before the run, and the check is now a test
(`tests/test_volume_continuation.cpp`).

![convergence](img/vf_convergence.png)

Every run stopped on an objective plateau after 198-224 iterations, about
10-25 min of compute each. The 4 % run's wall-clock time was 11 h because the
laptop slept during one iteration.

## 2. The parts

The shape changes character with the volume:

- **2 %:** a truss of round struts from the wall bolts to the hanger and to
  the skewed mount, plus a thin web.
- **4-6 %:** the struts grow and gain cross-bracing.
- **8 %:** the web closes into a curved shell around the pipe.
- **12 %:** a closed double-curved shell.

### 2 %

![2 % iso](img/vf2_iso.png)
![2 % axes](img/vf2_axes.png)
![2 % sections](img/vf2_sections.png)

### 4 %

![4 % iso](img/vf4_iso.png)
![4 % axes](img/vf4_axes.png)
![4 % sections](img/vf4_sections.png)

### 6 %

![6 % iso](img/vf6_iso.png)
![6 % axes](img/vf6_axes.png)
![6 % sections](img/vf6_sections.png)

### 8 %

![8 % iso](img/vf8_iso.png)
![8 % axes](img/vf8_axes.png)
![8 % sections](img/vf8_sections.png)

### 12 % (reference, from the full 3D test)

![12 % iso](img/vf12_iso.png)
![12 % axes](img/vf12_axes.png)
![12 % sections](img/vf12_sections.png)

The section sheets cut the optimized voxel design at a quarter, half and
three quarters of the envelope along each axis. Black is material; the
squares are the bolt bosses.

## 3. Strength and stiffness

> **Correction (2026-11-28): the safety factors in the first table below are
> wrong.** They, and the "away from the bosses" column, were set by the
> stress on the M4 hole wall of the upper wall bolt, at 2.2 mm from its axis.
> The model holds that wall rigidly, which makes the stress there a
> singularity of the model, not a material stress (THEORY 12.6). The
> "outside keep-solid" filter did not catch it, because the hole voxels that
> the exact hole surface partly fills are not feature voxels.
>
> Re-checked with the exported STL files and the same analysis, leaving out
> the voxels next to held and loaded nodes (`topopt_cli check`):
>
> | volume | mass | peak stress at 250 N, away from supports and loads | safety factor (solid PLA, 50 MPa) | skewed case | hanging load for SF 2, solid PLA | same, across layers (25 MPa) |
> |---|---:|---:|---:|---:|---:|---:|
> | 2 % | 11.9 g | 21.2 MPa | **2.36** | 2.97 | 295 N | 147 N |
> | 4 % | 23.8 g | 13.8 MPa | **3.62** | 7.48 | 452 N | 226 N |
> | 6 % | 35.6 g | 10.2 MPa | **4.88** | 10.5 | 610 N | 305 N |
> | 8 % | 47.5 g | 8.8 MPa | **5.67** | 12.7 | 709 N | 354 N |
> | 12 % | 71.2 g | 7.5 MPa | **6.69** | 15.5 | 836 N | 418 N |
>
> - **Where the peak is.** For 4-12 % it is still close to the upper bolt
>   (about 2.3 mm from its axis, near the boss's outer face). The bolt region
>   is idealised: a real joint clamps the boss face against the wall and
>   bears on the hole. It needs its own check. With M4 bolts and a few
>   hundred newtons the bearing stress is only a few MPa, but the clamping
>   and the wall are not modelled.
> - **What this means.** Even the 12 g part (2 %) carries 250 N with a
>   safety factor above 2 in solid PLA. Allowing for the weaker strength
>   across layers, it carries about 150 N with a factor of 2. The other
>   observations below (stiffness per gram constant, the lightest part
>   strongest per gram) still hold.


Each exported part was re-analysed (the "final part" check). The model is
linear, so stress scales with load. The last three columns give the hanging
load each part can carry with a safety factor of 2.

| volume | mass | max deflection, hanging / skewed | peak stress at 250 N (next to a bolt boss) | away from the bosses | safety factor at 250 N | hanging load for SF 2, solid PLA (50 MPa) | same, if the peak is across layers (25 MPa, assumed) | load per gram |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2 % | 11.9 g | 0.94 / 0.54 mm | 64 MPa | 52 MPa | **0.79** | 98 N | 49 N | 8.3 N/g |
| 4 % | 23.8 g | 0.43 / 0.23 mm | 47 MPa | 38 MPa | **1.06** | 133 N | 66 N | 5.6 N/g |
| 6 % | 35.6 g | 0.28 / 0.14 mm | 35 MPa | 28 MPa | **1.43** | 179 N | 89 N | 5.0 N/g |
| 8 % | 47.5 g | 0.21 / 0.10 mm | 30 MPa | 25 MPa | **1.65** | 206 N | 103 N | 4.3 N/g |
| 12 % | 71.2 g | 0.15 / 0.07 mm | 26 MPa | 21 MPa | **1.92** | 240 N | 120 N | 3.4 N/g |

The skewed case (150 N + 1.5 N m) is less critical. With solid PLA its safety
factors are 1.52 / 2.17 / 3.16 / 3.80 / 4.74.

What this shows:

- **Stiffness per gram is nearly constant.** It is 22-25 N/mm per gram for all
  five parts, so halving the mass roughly doubles the deflection. None of them
  deflects much: even the 12 g part moves under 1 mm at 250 N.
- **Strength per gram is highest for the lightest part** (8.3 vs 3.4 N/g).
  The peak stress grows more slowly than the mass falls.
- **The peak is always at the same spot,** where a generated member meets the
  upper wall-bolt boss at (2.2, 16.2, 11.8) mm. It is a sharp junction, so the
  "away from the bosses" column is the better guide to the members
  themselves (problem #2 of the earlier report: fillets at feature junctions).
- **None of these parts is designed for strength.** The goal was "stiffest
  part for this volume", and stress is only checked afterwards. That is why
  the safety factor at 250 N falls from 1.92 to 0.79.

## 4. Manufacturability

| volume | surface thinner than 2 mm | thinner than 1.67 mm (2 mm minus one export step) | overhang, best orientation (+X, wall face on the plate) | worst orientation (Y) |
|---|---:|---:|---:|---:|
| 2 % | 8.3 % | 2.0 % | 6.2 % | 22 % |
| 4 % | 2.9 % | 0.37 % | 6.1 % | 22 % |
| 6 % | 2.2 % | 0.14 % | 5.8 % | 23 % |
| 8 % | 0.27 % | 0.07 % | 6.2 % | 22 % |
| 12 % | 0.45 % | 0.08 % | 6.6 % | 21 % |

- **Printing orientation:** every part prints best standing on its wall face
  (build direction +X), with about 6 % of the surface overhanging. The open
  truss of the lighter parts has no closed shell that could trap support
  material.
- **The 2 mm rule weakens at low volume.** The minimum-thickness constraint
  was met in every run (g = 1.03-1.09e-6 against 1e-6), yet the 2 % part has
  2 % of its surface under 1.67 mm. The cause is that g is averaged over the
  whole design envelope (1.6 M voxels). With 6x less material, the same
  tolerance allows about 6x more thin material per gram. A slicer still prints
  members of 1.5-2 mm, but with fewer perimeters. Fix (proposed, not done): scale the tolerance with the volume
  fraction.

## 5. Your questions: PLA, print lines, infill

**What the program assumes.** It models solid, isotropic PLA: 3500 MPa
stiffness and 50 MPa yield in every direction. That describes a 100 %-infill
part loaded along its extruded lines. An FDM part differs in two ways, and
both make the program optimistic.

1. **Layer adhesion.** Strength across layers (pulling layers apart) is
   commonly measured well below the in-plane strength. Roughly half is a
   typical figure, and it varies a lot with temperature, layer height and
   cooling. Your intuition is right. If the peak stress next to the bolt boss
   pulls across layers, the 12 % part's "safety factor 1.92" at 250 N becomes
   about 1. With an assumed 25 MPa across layers, it carries about 120 N
   with a factor of 2, not 240 N (table above). The program does not yet know
   the build direction, so the table gives the conservative value as well.
   The direction of the peak stress relative to the layers was not computed.
2. **Infill.** With 20 % gyroid, only the perimeters and the top and bottom
   layers are solid. I measured how much of each part lies deeper than the
   walls, i.e. what the slicer would fill with infill:

   | volume | infill share with 2 walls (0.84 mm) | with 3 walls (1.26 mm) |
   |---|---:|---:|
   | 2 % | 28 % | 7 % |
   | 4 % | 44 % | 23 % |
   | 6 % | 49 % | 29 % |
   | 8 % | 55 % | 36 % |
   | 12 % | 63 % | 47 % |

   The lighter the part, the more of it is wall. A 2 % part printed with
   3 walls is effectively solid, so the program's numbers apply (apart from
   layer adhesion). The 12 % part at 20 % gyroid would be about half infill.
   It would be much weaker and softer than predicted, and also lighter than
   the 71 g listed. Topology-optimized parts should be printed with enough
   walls to be solid (or 100 % infill); the optimizer has already removed
   every gram it does not need.

**Is 250 N too high?** It is the load I chose for the sample, about 25 kg
hanging. For a PLA print with a safety factor of 2 it is demanding. The
optimizer itself reached it only at 12 %, and only with solid, along-the-line
strength. Since everything scales linearly, the table gives the load each
part actually supports. For example, the 6 % part (36 g) printed solid
carries about 180 N in-plane, or about 90 N if its peak is across layers.

**Correction needed in the program (proposed, not done):**

- A "PLA (FDM)" material with a lower strength across layers, used with the
  build direction once the program suggests one.
- An infill-aware mass estimate.
- Most important: make "lightest part with safety factor 2" the goal
  (problem #1 of the earlier report), so the volume follows from the load
  instead of being guessed.

## 6. Which one to print?

> **Updated with the corrected safety factors (2026-11-28).** For 250 N in
> solid, along-the-line PLA, every part meets a factor of 2. If the peak may
> pull across layers (25 MPa), the 6 % part (36 g, ~300 N) and heavier ones
> meet it, and the 4 % part (24 g, ~225 N) nearly does. The original advice
> below used the wrong numbers.


For 250 N with a real margin, none of the light ones: they would need the
strength-driven goal. For a lighter load, choose by the table. Up to about
90-100 N hanging, the **6 %** part (36 g) printed solid on its wall face meets
a factor of 2 even if the peak pulls across layers. Up to about 50 N, the
**2 %** part (12 g, 3 walls) does.

## 7. Changes made for this study

- Volume continuation for low volume fractions (`OptSettings::volStart`, 12 %
  for generated parts; `topopt_cli generate --vol-start 0` turns it off).
  THEORY 17.18, `tests/test_volume_continuation.cpp`.
- The CLI now prints the minimum-thickness constraint value at the end and
  says whether it was met (also `length_scale_g` in summary.json).
- The app has `--cam <yaw> <pitch>` (degrees) for scripted screenshots from
  any direction.
