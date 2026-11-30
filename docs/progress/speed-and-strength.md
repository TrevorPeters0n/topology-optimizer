# Faster runs, honest safety factors, lightest part with a safety factor

Work from 2026-11-26 to 11-28, after the volume study. Details and all
measurements:

- [docs/SPEEDUP_OPTIONS.md](../SPEEDUP_OPTIONS.md): speed;
- [improvements.md](improvements.md): the improvement list;
- [THEORY.md](../THEORY.md) 12.5, 13.1 and 17.18-17.21.

## 1. About 4x faster

Engineering options, as you chose (ML was left for later). Each was
benchmarked on the 3D bracket against criteria fixed beforehand:
compliance, final-part safety factor, thin surface, one piece and volume.

| | 12 % part | 4 % part |
|---|---|---|
| before | 203 iterations, 9.0 min | 224 iterations, 19 min |
| now | 32 + 70 coarse iterations, **2.2 min (x4.1)** | **5.0 min (x3.8)** |
| part | compliance -0.6 %, safety factor and thin surface as good or better | compliance +1.1 % |

What changed, now the defaults for generated parts:

- **Coarse-to-fine:** the first stages run on 1 mm voxels, the rest on the
  fine grid.
- **Adaptive projection steps:** when a minimum thickness is set.
- **Looser solves** while the design is still forming.
- **Stop at a 0.1 % plateau.**
- **Warm start** from an earlier design: CLI only (`--warm-start`).

Two bugs the faster schedule exposed were found by the test suite and fixed:

- floating-material removal ran too early and cut a load path;
- without a minimum thickness, fast sharpening left a motor mount attached
  by one voxel edge.

## 2. The safety factors in the earlier reports were wrong (too low)

Every "peak stress" in the 3D bracket reports sat on the wall of an M4 bolt
hole, which the model holds rigidly. That is a singularity of the model, not
a stress in the part. The program now leaves out the voxels next to supports
and loads when it computes the safety factor, and still shows the full peak
(THEORY 12.6, validated on a cantilever against beam theory within 1.5 %).

Corrected, solid PLA, 250 N:

| volume | 2 % | 4 % | 6 % | 8 % | 12 % |
|---|---:|---:|---:|---:|---:|
| reported before | 0.79 | 1.06 | 1.43 | 1.65 | 1.92 |
| **corrected** | **2.36** | **3.62** | **4.88** | **5.67** | **6.69** |

The parts were much stronger than reported. The corrections are marked in
both bracket reports. The bolt region itself is idealised and needs its own
joint check. Across layers (about half the strength) the numbers halve; the
new material "PLA (FDM, across layers)" uses 25 MPa.

## 3. Lightest part with a required safety factor

New setting **"required safety factor"** (app step 5, generated parts;
`"safety_factor"` in the setup file).

**With the stiffness goal** the program searches the volume fraction, each
run judged by its final part's safety factor. On the 3D bracket, with a
required safety factor of 2:

| run | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| volume | 12 % | 4 % | 1.58 % | 2.16 % | **1.92 %** |
| safety factor | 6.76 | 3.60 | 1.49 | 2.39 | **2.00** |

Result: **11.4 g**, five runs of 5-10 min each.

![safety factor 2](img/vfsf2_iso.png)
![safety factor 2, axes](img/vfsf2_axes.png)

STL: [stl/bracket_3d_sf2.stl](stl/bracket_3d_sf2.stl) (local; `*.stl` is
git-ignored).

**With "lightest part within limits"** the stress limit becomes yield / S,
with up to two correction runs if the final part misses. It needed three
fixes to work with the 2 mm rule and coarse-to-fine, and is slower and not
lighter (11.9 g, SF 1.98, ~45 min), so the search is the recommended way.

## 4. Smaller additions

- **Print orientation:** suggested in the CLI and app reports. 26 build
  directions, scored by the surface that needs support.
- **`topopt_cli check <setup> <part.stl> <result.bin>`:** re-analyses an
  exported part.
- **App:** a "coarse-to-fine (faster)" checkbox and the required safety
  factor; `--cam yaw pitch` for screenshots.

## 5. Still open

- **Thin surface at very low volume** (#9). At 2 %, 2.1 % of the generated
  surface is under 1.67 mm. Scaling the thickness tolerance with the volume
  was tried and rejected, because it did not meet its criteria. The thin
  material is at member ends at the bosses and in thin webs. Next step:
  measure the thickness rule on a plate.
- **Should the safety-factor search become the default goal for new
  setups?** That is your call: it means several runs per part.
- **Teardrop holes, export surface quality, smarter bolt-path clearance:**
  #3 (rest), #4, #5.
