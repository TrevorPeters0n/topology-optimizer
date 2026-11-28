# Full 3D test: a bracket with mounting holes in three directions

Run on 2026-11-25 after the "no floating material / 2 mm minimum" work
(docs/THICKNESS_PLAN.md), to test the program on a part that is genuinely 3D.
Everything below was produced by the program itself (`topopt_cli` and the app);
the numbers are copied from its output, the images are its screenshots.

## 1. The part we asked for

`samples/bracket_3d.generate.json`:

| feature | where | axis | role |
|---|---|---|---|
| Wall bolts: 4 x M4 (30 x 20 mm pattern, 9 mm bosses) | x = 0 | +X | bolted to a wall (support, all load cases) |
| Hanger: M6 hole, 13 mm boss | (55, 25, -35) | +Z | 250 N hanging load, straight down |
| Skewed mount: M5 hole, 11 mm boss | (45, -30, 30) | **(1, 1, 1)**: tilted in X, Y and Z at once | 150 N pull along its own axis + 1.5 N m twist about it |
| Keep-out: a 16 mm pipe | along Y through (30, ·, 0) | Y | no material may enter it |

Two load cases ("Hanging load", "Skewed pull and twist"), PLA, goal "stiffest
part with 12 % of the envelope", **minimum member thickness 2 mm** (so the
voxels were refined automatically from 1 mm to 0.667 mm: 112 x 128 x 144 =
2.06 M voxels, 1.62 M of them free to design). Every hole keeps its bolt path
clear through the whole envelope.

The setup in the app (blue: the bolted pattern; grey: the skewed mount,
selected; red: the loaded hanger; purple: the pipe):

![setup, 3D](img/bracket3d_setup_3d.png)

The same in the app with its panels: the checklist is green, the voxel panel
says the voxels were refined for the 2 mm minimum, step 5 shows the minimum
member thickness:

![setup, app](img/bracket3d_setup_app.png)

## 2. The run

`topopt_cli generate samples/bracket_3d.generate.json --export out/bracket_3d.stl`

- 203 iterations in 542 s (2.7 s per iteration, two load cases, 6.3 M degrees
  of freedom, 0.7 GB of GPU memory on the 6 GB laptop GPU); stopped on an
  objective plateau after the continuation (penalty 1 -> 3, projection
  sharpness 1 -> 32) had finished.
- No floating material had to be removed (0 voxels): the minimum-thickness
  rule leaves no one-voxel members for islands to come from.

![convergence](img/bracket3d_convergence.png)

## 3. The result

![the part](img/bracket3d_part_iso.png)

From +X (the wall side: the four bolt holes), from +Y (the pipe passes
through the round opening) and from +Z (top):

![from X](img/bracket3d_part_from_x.png)
![from Y](img/bracket3d_part_from_y.png)
![from Z](img/bracket3d_part_from_z.png)

Wall thickness (red would be thinner than 2 mm; there is almost none):

![thickness](img/bracket3d_thickness.png)

Von Mises stress, hanging load:

![stress](img/bracket3d_stress.png)

### Numbers

> **Correction (2026-11-28):** the safety factor 1.92 below, and "21.2 MPa
> (SF 2.36) away from the bosses", were set by the stress on the rigidly held
> M4 hole wall, a singularity of the support model (THEORY 12.5). Away from
> supports and loads the peak is 7.5 MPa, a safety factor of 6.7 in solid
> PLA. The part was far stronger than reported, and its weakness is
> its weight, not its strength. See bracket-3d-volume-study.md section 3.


| | value |
|---|---|
| exported part | one piece, watertight, 1.84 M triangles, 57 463 mm^3, **71.3 g PLA**, 65 x 72 x 78 mm |
| export vs optimized design | volume -0.58 %; stiffness +2.3 % / -0.1 % compliance (hanging / skewed) |
| deflection (voxel model, largest) | 0.15 mm under 250 N; 0.07 mm in the skewed case |
| final-part peak stress, hanging | 26.0 MPa next to a wall-bolt boss -> **safety factor 1.92** (target 2.0); 21.2 MPa (SF 2.36) away from the bosses |
| final-part peak stress, skewed | 10.5 MPa, safety factor 4.74 |
| wall thickness (slicer-style, generated surface) | 99.6 % >= 2 mm; 0.45 % between 1.5 and 2 mm (0.08 % under 1.67 mm, i.e. one export step); nothing under 1.5 mm |
| floating pieces / sealed internal cavities | none / none |
| pipe clearance, bolt paths | respected exactly (keep-outs and holes are exact surfaces) |

### Manufacturability (FDM printing)

Overhang share of the surface (facing down more than 45 degrees, as a slicer
counts it) for each build direction, and the 45-degree check on the voxels:

| build direction | overhang surface | unsupported voxels | comment |
|---|---:|---:|---|
| **+X** (wall face on the plate) | **6.6 %** | **0.54 %** | best: the wall face is flat (254 mm^2 on the plate), wall holes vertical |
| -X | 9.4 % | 0.96 % | |
| +Z | 14.4 % | 1.51 % | |
| -Z | 15.9 % | 2.05 % | |
| -Y / +Y | 20-21 % | 2.5 % | worst |

Printed standing on its wall face (+X), the part needs little support: a few
patches under the curved shell's underside and inside the skewed hole's
channel. The M6 hanger hole then lies horizontal (prints with a slight droop;
a teardrop shape would avoid it) and the skewed M5 hole is inclined 55
degrees from vertical (fine). The shell has no sealed cavities, so support
material can be removed. With "printable without supports" (+X) the remaining
6.6 % could be designed out at a small stiffness cost (1.5-3.5 % on the wall
bracket).

Rating: **moderately easy** to print FDM in the +X orientation; hard in Y.
Machining or casting would be impractical (organic double-curved shell,
inclined holes, internal channel).

## 4. Analysis

### Does it look optimized?

For the goal it was given, yes:

- The optimization converged (objective plateau, design 99.6 % black and
  white), every constraint was met (volume 12.0 %, minimum thickness), and the
  exported part behaves like the optimized design (within 2.3 %).
- The shape is what mechanics predicts for these loads: a twist about an
  inclined axis plus a bending load wants a closed, curved shell (closed
  sections resist torsion far better than open ones), wrapped around the pipe,
  with struts carrying the hanger load back to the wall bolts.

But the goal itself is the weak point: "stiffest part using 12 % of the box"
produced a 71 g part that deflects only 0.15 mm under 250 N - far stiffer than
a typical bracket needs - while its stress safety factor ends at 1.92, just
under the target of 2. The program has the right tools for a lighter part
(minimum volume with a stress limit and deflection limits), but the default
goal does not ask for it.

### Successes

- Three mounting directions including a compound (1, 1, 1) axis: all holes
  exact, round, at the right angle, bolt paths clear.
- The pipe keep-out is respected exactly; material routes around it.
- One piece, watertight, no floating material, no sealed cavities.
- Minimum thickness 2 mm held: nothing under 1.5 mm, 0.08 % within one export
  step of the limit; the voxel size was refined automatically.
- The final-part check (exported surface, re-analysed) agrees with the
  optimizer within 2.3 %, and warns honestly that the safety factor is
  below 2.
- 2 M voxels in 9 minutes on a laptop GPU.

### Failures and weaknesses

1. **Safety factor 1.92 < 2.** The stiffness goal does not control stress; the
   peak sits where a generated member meets a wall-bolt boss (a sharp
   junction at a keep-solid region).
2. **Heavy for the job (71 g).** A consequence of the volume-fraction goal on
   a large envelope.
3. **Visible terracing** (stair-step contour lines) on the shallow, gently
   curved shell surfaces (visible from +Z), and **jagged seams** where the
   smoothed surface meets an exact boss surface (hanger rim, skewed boss).
4. **The skewed hole's clear bolt path cuts a long slot** through the shell:
   "keep the bolt path clear" clears the whole envelope along the axis,
   although a bolt only needs its length plus head clearance on one side.
5. **Not printability-aware by default**: 6.6-21 % overhang depending on how
   it is placed; the program does not suggest an orientation.
6. Minor UI issues found while documenting (fixed): unscaled input fields on a
   200 % display, the grid estimate ignoring the refined voxel size, a log
   line printing the unrefined size.

### What the program does well

- Exact features and keep-outs in an otherwise voxel-based method.
- Robust 3D load handling (forces, torques about arbitrary axes, multiple
  cases), validated physics, an honest final-part check.
- Manufacturing rules that are now measured on the real export (wall
  thickness, connectivity), not assumed.

## 5. What to tackle next (most important first)

1. **Goal: "lightest part that is strong and stiff enough" by default** for
   generated parts: minimum volume with the stress limit set from a safety
   factor (default 2) and optional deflection limits, instead of a volume
   fraction. This fixes failures 1 and 2 together. Needs a check that the
   stress constraint and the minimum-thickness constraint work well together
   (not tested yet).
2. **Stress at feature junctions**: fillet the joint between generated
   material and bosses (or exclude a thin rim of the keep-solid region from
   the stress measure consistently), so peaks next to bolts are real and
   controllable.
3. **Build orientation**: evaluate the six (or more) build directions on the
   result and suggest the best; optionally re-run with "printable without
   supports" in that direction; make horizontal holes teardrop-shaped.
4. **Export surface quality**: remove terracing on shallow slopes (higher
   export resolution where the surface is shallow, or a better smoother) and
   blend the seams at feature surfaces.
5. **Smarter bolt-path clearance**: clear only the bolt's length and the
   head/tool side, set per hole.
6. **Coarse-to-fine** (plan step 6): the 2 mm rule makes runs ~3.4x longer;
   most iterations could run on the 1 mm grid.
7. Re-check the quad frame's perimeter rail with the new boundary handling
   (it may have been the filter edge effect that step 3 removed).
