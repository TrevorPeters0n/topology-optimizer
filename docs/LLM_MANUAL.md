# Topology Optimizer: operating manual for AI agents

Audience: an LLM or other automated agent that must use this program to
design parts, run experiments and report results. It is self-contained.
Human-oriented material: `docs/TUTORIAL.md` (walkthrough with screenshots)
and `docs/THEORY.md` (the physics and validation, by section number).

Read sections 1-4 before your first run. Section 10 lists the mistakes that
produce wrong conclusions.

---

## 1. What the program is

GPU topology optimization for 3D-printed parts. Two modes:

- **Generate** (main mode). You describe *features* (holes, bolt patterns,
  pads, tubes, blocks) that the part must contain, *keep-outs* that must stay
  empty, *load cases* (supports, forces, torques, masses with g-loads) and a
  *goal*. The program voxelizes a box around the features (the *envelope*),
  optimizes the material layout, and exports a smooth, watertight STL with
  exact feature surfaces.
- **Optimize an existing part.** A CAD part (STEP/STL) with supports and
  loads assigned to its faces in the desktop app. Material is removed from
  inside the part. Mostly used interactively; see section 8.

**Physics:**

- Linear elastic, small deflections, static loads, isotropic material.
- 3D hexahedral finite elements on a voxel grid, solved on the GPU
  (multigrid-preconditioned CG).
- Densities with SIMP penalization, a density filter and Heaviside
  projection; optimizer MMA.

**Validated:** solver against analytic and reference solutions; sensitivities
against finite differences; the final-part stress check against beam theory
and Kirsch (plate with a hole). Each validation is a test in `tests/`, and
THEORY.md gives the numbers.

**Not modelled** (state these limits when you report results):

- layer adhesion is modelled only for strength and only with a layer-aware
  material ("PLA (FDM, layer-aware)", THEORY 12.7): stiffness stays
  isotropic, in-layer strength isotropic (no raster angle), and the
  strength values are typical, not measured for a given printer;
- infill (parts are analysed as 100 % solid);
- creep, fatigue, buckling, contact, bolt preload, large deflections;
- dynamic loads (a g-load is a static equivalent).

**Units everywhere:** mm, N, N mm (torque), MPa (stress, modulus), g (mass),
g/cm^3 (density), g (acceleration, multiples of 9.80665 m/s^2).

**Hardware:**

- An NVIDIA GPU is required (tested on an RTX 3050 laptop, 6 GB).
- One optimization at a time per GPU. Do not start parallel runs; they share
  the GPU and each slows down.
- On laptops, long GPU runs drain the battery faster than a small charger
  supplies, and the machine may sleep. Prefer short runs and coarse voxels
  for exploration.

## 2. Files and executables

Project root (Windows). Executables in `build\` after `build.bat`:

- `topopt_cli.exe`: headless, for agents.
- `topopt_app.exe`: desktop app; also scriptable for screenshots, see 8.3.

**DLL path.** If a run fails with a missing cudart DLL, prepend
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin` and `...\bin\x64`
to `PATH`.

**Samples** (`samples\`):

| file | what it shows |
|---|---|
| `bracket_3d.generate.json` | wall bracket, holes on 3 axes (one on (1,1,1)), pipe keep-out, 2 load cases, 2 mm minimum |
| `bar_hook_bracket.generate.json` | test bracket hanging on two horizontal 15 mm bars 90 mm apart: hook over the top bar, saddle against the bottom one, a weight rod 45 mm out with a lip; keep-outs that keep it removable; layer-aware PLA; lightest part with safety factor 2 for 10 kg |
| `nema17_motor_mount.generate.json` | the tutorial part: tilted NEMA 17 motor on 2020 extrusion. Pads, hole mounts, bolt pattern, tube; box, cylinder, sphere and a rotated box keep-out; a Z-only support; force, torque about a tilted axis, a mass with an offset, two load cases with g-loads; a deflection limit along a direction; mirror symmetry; a gram budget |
| `quad_250.generate.json`, `quad_plate.generate.json`, `quad_free.generate.json` | multirotor frames: N-fold symmetry, flat plate, free body |
| `motor_arm.generate.json`, `wall_bracket_*.generate.json` | smaller examples |

Generate a template file:

- `topopt_cli generate --example f.generate.json` (wall bracket);
- `topopt_cli generate --quad f.generate.json --motors 4 --wheelbase 250`.

## 3. The setup file (`*.generate.json`)

JSON object with `"format": "topopt-generate-1"`. Unknown keys are ignored.
Missing keys take the defaults shown. All vectors are `[x, y, z]`.

### 3.1 Top level

| key | type | default | meaning |
|---|---|---|---|
| `format` | string | required | `"topopt-generate-1"` |
| `voxel_size_mm` | number | 1.0 | voxel edge. With a minimum thickness the effective size is `min(voxel_size_mm, min_thickness_mm / 3)` |
| `margin_mm` | 6 numbers | 10 each | envelope margins `[-X, +X, -Y, +Y, -Z, +Z]` added to the bounding box of all features |
| `material` | object | see 3.6 | |
| `export_upsample` | int 1-3 | 2 | the export surface is built at voxel / n |
| `smooth_iters` | int | 10 | Taubin smoothing passes of the generated surface (feature surfaces stay exact). Shallow, flat areas are also smoothed of voxel terraces (moving at most half a voxel), and generated material blends into features with a small fillet (THEORY 17.23) |
| `features` | array | [] | 3.2 |
| `keep_outs` | array | [] | 3.3 |
| `load_cases` | array | one case "Load case 1" | 3.4 |
| `loads` | array | [] | supports, forces, torques (3.4) |
| `masses` | array | [] | 3.4 |
| `deflection_limits` | array | [] | 3.5 |
| `reference_feature` | int | -1 | free bodies: feature whose rigid motion is subtracted (-1 = the one carrying the most mass) |
| `mass_budget_g` | number | 0 | stiffness goal: material budget in grams instead of `volfrac` (needs a material density) |
| `shape_rules` | object | none | 3.6 |
| `settings` | object | | 3.7 |

Indices: `feature` refers to the position in `features` (0-based);
`load_case` to the position in `load_cases`.

### 3.2 Features

Common keys:

- `name` (string);
- `kind`: `hole_mount` | `bolt_pattern` | `pad` | `tube` | `block` | `hook`;
- `pos_mm`: the centre (Tube: the start point);
- `axis` (need not be unit length);
- `angle_deg`: rotation about the axis; bolt patterns, pads, blocks.

**Every feature is centred on `pos_mm`:**

- a boss of height h spans `pos - h/2 * axis` to `pos + h/2 * axis`;
- a pad or block of thickness/height h does the same.

**Local frame (u, v, w).** w = axis, normalized. Let `ref = (0,0,1)` if
|w.z| < 0.9, else `(1,0,0)`. Then:

- `u0 = normalize(ref x w)` and `v0 = w x u0`;
- rotate by `angle_deg` about w: `u = cos(a) u0 + sin(a) v0`, `v = w x u`;
- `size_a_mm` and `spacing_a_mm` run along u; `size_b_mm` and `spacing_b_mm`
  along v.

Resulting directions with angle 0:

| axis | u (size A) | v (size B) |
|---|---|---|
| +Z | -Y | +X |
| +X | +Y | +Z |
| +Y | -X | +Z |

| kind | keys used (defaults) | geometry |
|---|---|---|
| `hole_mount` | `hole_mm` (3.2), `boss_mm` (7), `height_mm` (4), `keep_clear` (true) | one boss of diameter boss_mm and length height_mm along w, with a hole of hole_mm |
| `bolt_pattern` | as hole_mount, plus `circular` (false), `spacing_a_mm` (16), `spacing_b_mm` (19), `count` (4), `circle_mm` (20) | rectangle: 4 bosses at (+-A/2, +-B/2) in (u, v). Circle: `count` bosses on a circle of diameter `circle_mm`, the first on +u |
| `pad` | `size_a_mm` (20), `size_b_mm` (20), `height_mm` = thickness, `keep_clear` | a solid rectangular plate; its face points to +w |
| `block` | `size_a_mm`, `size_b_mm`, `height_mm` | a solid box; `keep_clear` has no effect |
| `tube` | `pos_mm` = start, `end_mm` = end, `boss_mm` = outer diameter, `hole_mm` = inner diameter (0 = solid rod), `keep_clear` | a cylinder between two points; `axis` is ignored |
| `hook` | `pos_mm` / `end_mm` = the bar's centre line over the hook's width, `hole_mm` = inside (bar + clearance, e.g. +1), `boss_mm` = outside, `axis` = towards the middle of the arc, `arc_deg` (200; < 360), `contact_dir` (default = `axis`), `contact_deg` (0 = whole arc), `keep_clear` | an open arc around a bar (THEORY 17.26). The side opposite `axis` stays open: a channel of the bore's width leads out past the outside, so it never closes into a ring. Use about 200 degrees for a hook hanging over a bar, 60-100 for a saddle leaning on one |

**`keep_clear`:**

- holes: by default (`head_side` 0), no material along the hole axis
  anywhere in the envelope, in both directions, so a bolt fits;
- pad: no material on the +w side over the pad's footprint, so a mating part
  fits;
- tube: the bore is kept empty along its whole axis line;
- hook: the bar is kept empty along its whole line (the opening channel is always kept).

Set it false when material may cover a hole on one side, e.g. a blind
thread.

**Clearing only the bolt's room** (`hole_mount`, `bolt_pattern`, with
`keep_clear` true):

| key | default | meaning |
|---|---|---|
| `head_side` | 0 | 0 = whole axis; +1 / -1 = the bolt head rests on the boss face on the +w / -w side |
| `head_dia_mm` | 0 | diameter cleared on the head side (0 = 2 x `hole_mm`) |
| `head_clear_mm` | 15 | how far beyond the boss face the head side is cleared (head + tool) |
| `shank_clear_mm` | 10 | how far beyond the other face the shank is cleared (hole diameter) |

Use it when a whole-axis bolt path would cut a slot through material that
the bolt never reaches (a skewed hole crossing a shell). The setup check
suggests it when a bolt path cuts another feature.

**Interfaces.** Supports and loads act on a feature's *interface* nodes:

- holes: the hole wall;
- pad: its front face;
- tube and block: the whole body;
- hook: the inside surface within `contact_deg` of `contact_dir`, where the bar bears. Point `contact_dir` where the bar's reaction pushes (e.g. top-back of a bar the part hangs from and leans forward on); hold only the direction the bar can push in (a saddle: the direction into the bar).

**Features are always solid** and never optimized away. Avoid features
thinner than about 2 voxels; the checker warns.

### 3.3 Keep-outs

`{name, kind: box|cylinder|sphere, pos_mm, axis, angle_deg, size_a_mm, size_b_mm, size_c_mm}`

- **box:** edges `size_a_mm` (along u), `size_b_mm` (along v) and
  `size_c_mm` (along the axis), centred on `pos_mm`.
- **cylinder:** diameter `size_a_mm`, length `size_c_mm` along the axis,
  centred on `pos_mm`.
- **sphere:** diameter `size_a_mm`.

A keep-out removes the design space inside it and **also overrides
features**: a feature inside a keep-out is cut, with a warning. Keep them
apart.

### 3.4 Load cases, loads, masses

- `load_cases`: `[{name, weight (1.0), enabled (true), g_load ([0,0,-1])}]`.
  The stiffness goal minimizes the weighted sum of the cases' compliances.
  `g_load` scales the masses only (see below).
- `loads`: `[{kind: support|force|torque, feature, load_case, fix, force_N,
  torque_Nmm}]`.
  - **support:** `fix` `[bx, by, bz]` (booleans) says which directions are
    held at the feature's interface. All true = clamped / bolted.
  - **force:** `force_N`, the total force. It is spread over the interface
    as the smallest nodal forces with exactly that resultant, acting at the
    interface centroid.
  - **torque:** `torque_Nmm`, a pure couple (zero net force), right-hand
    rule.
  - Several entries can target the same feature and case. A zero
    force/torque is ignored.
- `masses`: `[{name, feature, mass_g, offset_mm}]`. The mass is attached to
  the feature's interface, its centre at `feature pos + offset_mm`. In every
  load case it adds the force `mass_g/1000 * 9.80665 * g_load` (N) at its
  centre, which also gives a moment when offset.

**Every enabled load case must be held.** Either:

- give at least one feature a support, enough to prevent rigid motion (one
  hole mount alone acts as a hinge: error); or
- leave the case without any support, which makes it a **free body** (e.g.
  a drone in flight). The program then applies inertia relief: the loads are
  balanced by the accelerations of the masses, and a 3-2-1 hold removes
  rigid motion. Free bodies need masses unless the applied loads already
  balance each other exactly (error otherwise); deflections are reported
  relative to `reference_feature`.

### 3.5 Deflection limits

`[{feature, load_case, limit_mm, any_direction (true), direction ([0,0,-1])}]`

The mean movement of the feature's interface in that load case must stay
at or below `limit_mm`:

- `any_direction` true: the magnitude counts;
- false: the component along `direction` counts.

Movement is relative to the supports (free bodies: to the reference
feature). Each limit is a constraint of the optimization in both goals.
With the minimum-volume goal and deflection limits only, every loaded
feature must have a limit (checker error otherwise).

### 3.6 Material and shape rules

- `material`: `{name, E_MPa, nu, yield_MPa, density_g_cm3,
  yield_across_layers_MPa, interlayer_shear_MPa, print_wall_mm,
  print_infill}`. `print_wall_mm` (default 0.8) and `print_infill` (0..1,
  default 0.15) are the slicer settings for the printed-mass estimate only
  (THEORY 17.25); the analysis assumes solid material. The two layer keys
  are 0 by default, which means isotropic. With `yield_across_layers_MPa` > 0,
  `yield_MPa` is the strength along the layers, and the final part is checked
  for every print orientation (THEORY 12.7). `interlayer_shear_MPa` 0 means
  across / sqrt 3. Library (`topopt_cli info`):

  | name | E [MPa] | nu | yield [MPa] | across layers / shear [MPa] | density |
  |---|---:|---:|---:|---:|---:|
  | PLA | 3500 | 0.36 | 50 | | 1.24 |
  | PLA (FDM, across layers) | 3500 | 0.36 | 25 | | 1.24 |
  | PLA (FDM, layer-aware) | 3500 | 0.36 | 50 | 25 / 14.4 | 1.24 |
  | PETG | 2100 | 0.38 | 45 | 1.27 |
  | ABS | 2200 | 0.35 | 40 | 1.04 |
  | Standard resin | 2800 | 0.35 | 55 | 1.18 |
  | Tough resin | 1600 | 0.40 | 35 | 1.15 |
  | Aluminum 6061-T6 | 68900 | 0.33 | 276 | 2.70 |

  For FDM parts use `PLA (FDM, layer-aware)`. The report then gives the
  safety factor for each print orientation, and suggests the orientation
  with the least support that reaches the required safety factor. Write
  that orientation into your answer: the part is only that strong when
  printed so.

  `PLA (FDM, across layers)` (25 MPa in every direction) is the older,
  simpler choice. It is close to the layer-aware result, but not always on
  the safe side (wall bracket: 3.89 vs 3.63).

- `shape_rules`:
  `{mirror: [bx, by, bz], fold: 1-8, fold_axis: 0|1|2, flat: bool, flat_axis: 0|1|2, auto_centre: true, centre_mm}`.
  - `mirror[0]` = symmetric across the plane normal to X.
  - `fold` = N-fold rotational symmetry about `fold_axis` (0 = X, 1 = Y,
    2 = Z); N = 2 and 4 are exact on the grid.
  - `flat` = one 2D outline extruded through the envelope along `flat_axis`
    (the thickness comes from the margins and features).
  - The centre is the envelope centre unless `auto_centre` is false.
  - Make the features and loads consistent with the symmetry; the design is
    symmetrized regardless.

### 3.7 Settings

| key | default | meaning |
|---|---|---|
| `formulation` | `"min_compliance"` | `"min_compliance"` = stiffest part for a material budget; `"min_volume"` = least material subject to limits |
| `volfrac` | 0.3 | min_compliance: material share of the envelope, **including the features' own volume**. With `safety_factor`: the first guess of the search |
| `safety_factor` | 0 | > 0: required final-part safety factor (yield / peak stress away from supports and loads); needs `yield_MPa`. With min_compliance: **volume search** (section 5.2). With min_volume: stress limit = yield / S, plus up to 2 correction runs |
| `stress_constraint`, `stress_limit_MPa` | false, 0 | explicit stress limit (relaxed p-norm of von Mises, keep-solid voxels excluded) |
| `compliance_limit_Nmm` | 0 | min_volume: compliance limit per load case |
| `min_thickness_mm` | 0 (the app's default for new setups is 2) | minimum member thickness of the generated material. Sets the filter radius to this value and refines the voxels to <= min/3. **Use 2 for FDM** |
| `rmin_mm` | 1.5 | density filter radius (overridden by `min_thickness_mm`) |
| `overhang_dir` | -1 | printable without supports for build direction 0..5 = +X, -X, +Y, -Y, +Z, -Z (the direction the part grows on the printer); -1 = off. Costs time and some stiffness |
| `coarse_to_fine` | true | first stages on coarser voxels for large parts (>= 300 K design voxels). About 2x faster, same quality |
| `max_iter` | 300 | iteration limit; runs normally stop earlier on a plateau |
| `robust` | false | experimental; do not use |

Applied automatically to generated parts (not settable in the file):

- floating material removed in the final stage;
- volume continuation (start at 12 %) when `volfrac` < 0.12;
- adaptive projection steps when a minimum thickness is set;
- looser early solves;
- stop on a 0.1 % plateau.

### 3.8 A minimal valid file

```json
{
  "format": "topopt-generate-1",
  "voxel_size_mm": 1.0,
  "margin_mm": [6, 6, 6, 6, 6, 6],
  "material": {"name": "PLA (FDM, across layers)", "E_MPa": 3500, "nu": 0.36, "yield_MPa": 25, "density_g_cm3": 1.24},
  "features": [
    {"name": "Wall", "kind": "bolt_pattern", "pos_mm": [0, 0, 0], "axis": [1, 0, 0], "hole_mm": 4.3, "boss_mm": 9, "height_mm": 5, "spacing_a_mm": 30, "spacing_b_mm": 20},
    {"name": "Load", "kind": "hole_mount", "pos_mm": [50, 0, -20], "axis": [0, 0, 1], "hole_mm": 6.4, "boss_mm": 13, "height_mm": 8}
  ],
  "load_cases": [{"name": "Hanging", "weight": 1, "enabled": true}],
  "loads": [
    {"kind": "support", "feature": 0, "load_case": 0, "fix": [true, true, true]},
    {"kind": "force", "feature": 1, "load_case": 0, "force_N": [0, 0, -100]}
  ],
  "settings": {"formulation": "min_compliance", "volfrac": 0.08, "min_thickness_mm": 2.0, "max_iter": 300}
}
```

## 4. Running it (CLI)

```
topopt_cli generate <setup.generate.json> [--export <part.stl>] [--out <dir>] [options]
```

| option | effect |
|---|---|
| `--export <file.stl>` | write the final part and run the final-part check (always use it when you need trustworthy stress numbers) |
| `--out <dir>` | write `density.bin`, `design.bin`, `result.bin`, `history.csv`, `summary.json` |
| `--h <mm>` | voxel size override (a minimum thickness still refines it) |
| `--upsample <n>`, `--smooth <n>` | export detail and smoothing |
| `--min-sf <x>` | warning threshold for the safety factor (default 2; with `safety_factor` set, that value) |
| `--max-iter <n>` | iteration limit |
| `--no-coarse-to-fine`, `--coarse-to-fine` | turn the coarse stage off / force it on |
| `--warm-start <design.bin> [--warm-beta b]` | start from an earlier run's design (same or similar setup) |
| `--stress-limit <MPa>`, `--min-volume`, `--compliance-limit <N mm>` | goal overrides |

**Other commands:**

- `topopt_cli check <setup.generate.json> <part.stl> <result.bin>
  [--material "<library name>"] [--min-sf S]`: re-analyse an exported part
  (same report as a run's final part). `--material` checks the part as
  another library material, e.g. `"PLA (FDM, layer-aware)"` for the
  per-orientation strength.
- `volume_fraction_of` (setup key): `"free_space"` makes `settings.volfrac`
  a share of the envelope minus the features (THEORY 17.29); `"envelope"`
  (the default for files without the key) counts the features too.
- Minimum volume with `safety_factor` S also holds buckling: a constraint keeps the voxel model's
  buckling factor >= S from beta 8 on (THEORY 17.32), and after the run strength and buckling are
  each corrected (up to three reruns, also removing material when the part is more than 10 %
  stronger than needed; THEORY 17.33). The iteration log shows `buckling F (n steps)`. Expect about
  3-4 x the time per iteration once it is on (the bar-hook bracket: about 1.1 s before, 3.7 s after,
  plus a Lanczos run of 20-50 s every 10-40 iterations; the whole bracket about 11 minutes, of which
  the buckling constraint is about half; docs/progress/generation-speed.md). `TOPOPT_PROFILE_BUCKLING=1` prints where the
  time goes; `TOPOPT_BUCKLING_CHECK=1` prints how well the cheap update agrees with Lanczos. `--no-buckling` switches both the constraint and the
  final check off.
- `topopt_cli buckling <setup.generate.json> <part.stl> [--min-sf S]`: the
  buckling check of an exported part alone (no result file needed).
- `topopt_cli thickness <part.stl> [--min 2] [--setup setup.generate.json]`:
  wall thickness measured like a slicer (rays inward from every triangle).
- `topopt_cli info`: GPU and material library.
- `topopt_cli --help`: all commands.

**Exit codes:**

- 0 = done;
- 2 = setup errors (printed as `ERROR: ...`; nothing was run), or the GPU
  cannot be used (`error: No NVIDIA graphics card found ...`, `... driver is
  too old ...`, `... has no GPU code for ...`). Commands that need no GPU
  (`thickness`, `voxelize`, `isosurface`, `generate --example/--quad`) still
  run;
- 1 = a safety-factor search found no passing volume, or another failure.

**Run time** (RTX 3050 laptop, 2 mm minimum, so 0.667 mm voxels):

| envelope | size | time |
|---|---|---|
| ~75 x 85 x 96 mm | ~2 M voxels | 2-5 min per run |
| ~45 x 70 x 80 mm | ~0.7 M voxels | 1.5-2.5 min |

Run time scales roughly with the voxel count. A 3 mm minimum allows 1 mm
voxels: 3.4x fewer voxels.

### 4.1 What the output means (stdout)

Lines in order. Parse these:

1. `ERROR:` / `WARNING:` / `NOTE:` from the setup check.
2. `Generate: ... envelope voxels: N design + M feature voxels of h mm`.
3. `Coarse-to-fine: stage 1 ...` / `Stage done: ...` / `stage 2 ...`, if
   used.
4. An iteration table:
   `iter  obj [N mm]  volume  change  p  beta  PCG its  time [s]`.
   - obj = weighted compliance; it rises while p and beta increase. That is
     normal: compare designs only at the end.
5. `Stopped: <reason>` (objective plateau / design change below tolerance
   / maximum iteration count / volume no longer falling).
6. `Floating material: ...`.
7. `Final design: weighted compliance ..., volume fraction ...`.
8. `Minimum member thickness constraint: g = ..., limit ... (met|NOT met)`.
9. "Optimized field" table: voxel model, a rough guide only.
10. `Wall thickness of the export: X % of the generated surface under T mm, Y % under T-step mm`.
11. **`Final part (...)`**: the numbers to trust.
    - `surface: N triangles, watertight, enclosed volume V mm^3 (+-x % vs the optimized field), mass m g`.
    - `Print orientation ...`: the 26 standard build directions ranked by
      the surface that needs support (the first three, plus the one made
      printable for).
      - With a layer-aware material each row adds `SF s (what limits it,
        'load case')`. What limits it is one of: `in the layers`, `layers
        pulled apart`, `layer bond sheared`.
      - The last line names the weakest of them.
      - With `overhang_dir`, the row of that direction is marked `<- made
        printable for this one`.
    - `Any angle (N directions, M checked exactly)` (THEORY 17.27), then:
      - `easiest to print:` the least support that reaches the required
        safety factor (`--min-sf`, the setup's `safety_factor`, else 2);
      - `strongest:` the highest safety factor at any angle (layer-aware
        materials only).
      - Each gives `up = <direction>` and the side that goes on the plate,
        the support share, the plate contact and height. With a
        layer-aware material it adds `SF s (what limits it, 'case'):
        predicted to break at about s x the loads`.
    - `Buckling (linear, voxels of v and 2v mm, extrapolated)` (THEORY 17.28),
      generated parts: per load case `buckles at about F x the loads` and
      where it folds most; `Predicted failure: about X x the loads, by
      material strength | BUCKLING`; a warning when F is below the required
      safety factor. Then `Safety factor of the part, buckling included`
      when buckling is lower: that is the factor acted on (warning, volume
      search, `summary.json` `final_part.min_safety_factor`, plus
      `final_part.buckling: {factor, voxel_mm, governing_case,
      strength_safety_factor}`). A buckling-limited part needs thicker
      compressed members: raise `min_thickness_mm` or the volume. Linear
      buckling is an upper limit (real parts fold 10-30 % earlier).
      `--no-buckling` skips it (about a minute on a 30 x 100 x 75 mm part).
    - With `--export part.stl`: `print-ready copies ...: part_print_easiest.stl
      part_print_strongest.stl part_print.txt`. The STLs are the part
      rotated so the plate side is at z = 0 and the build direction is +Z;
      the .txt has the orientations and the OrcaSlicer steps. Hand the user
      the `_print_` file to slice, not the plain export.
    - Per load case: compliance, **peak vM [MPa] away from supports and
      loads**, **safety factor**, location, then the peak including supports
      and loads (a singularity of the rigid support, not a material stress)
      and its location.
    - The deflection-limit table, if any.
    - `printed with W mm walls and I % infill: about M g (solid S g; C % of
      the volume is deeper than the walls)`: printed-mass estimate. With
      C > 10 a `note:` follows. It says the safety factors assume solid
      material and gives the wall thickness that prints the part solid.
      `summary.json` `final_part`: `printed_mass_g`, `solid_mass_g`,
      `printed_volume_mm3`, `core_volume_mm3`, `print_wall_mm`,
      `print_infill`.
    - `Lowest safety factor of the final part S` or `WARNING: lowest safety
      factor ... below ...`.
      - With a layer-aware material it reads `... printed +X, layer-aware
        (along the layers only, as in the table: 7.77) 3.63`. The first
        number is the one that counts. The volume search and
        `summary.json` (`final_part.min_safety_factor`, plus `orientations`,
        `suggested_orientation`, `print_easiest` and `print_strongest`:
        `{name, up, plate_side, support_share, plate_area_mm2, height_mm,
        safety_factor, governed_by, governing_case}`) use it. The
        safety factor that counts is the easiest orientation's.
12. With `safety_factor` and the stiffness goal: `== Search run k: volume
    fraction v -> final-part safety factor s`, a summary table, and
    `Lightest part with safety factor >= S: volume fraction v`.

**`summary.json`** (in `--out`):

- `iterations`, `stop_reason`, `objective_Nmm`, `volume_fraction`,
  `compliance_Nmm` (per case), `mass_g`, `material_volume_mm3`;
- `length_scale_g` (with a minimum thickness);
- `min_safety_factor` and `load_cases[]`: **voxel model**;
- `final_part.min_safety_factor` and `final_part.load_cases[]`
  (`peak_von_mises_MPa`, `peak_at_supports_and_loads_MPa`,
  `compliance_Nmm`): **use these**.

**`history.csv`:** `iter, objective_Nmm, volume, change, penal, beta,
pcg_iters, seconds`. For a coarse-to-fine run it covers the fine stage only.

## 5. Recipes

### 5.1 Stiffest part for a given mass

`formulation: min_compliance`, `volfrac` (share of the envelope) or
`mass_budget_g`. Compare candidate designs by final-part compliance (lower =
stiffer) at equal mass.

### 5.2 Lightest part that is strong enough (recommended way)

`formulation: min_compliance`, `safety_factor: 2`, `volfrac`: a first guess
(e.g. 0.06).

- The CLI runs the stiffness optimization at a sequence of volume fractions:
  - first a power-law extrapolation, SF ~ volume^0.6;
  - then log-log interpolation between failing and passing runs.
- It stops when a run passes (>= 0.98 S) within 8 % above S, or the bracket
  is narrower than 5 %.
- It then leaves the files of the lightest passing run.
- Typically 3-5 runs. 3D bracket example: 12 % -> SF 6.76, 4 % -> 3.60,
  1.58 % -> 1.49, 2.16 % -> 2.39, 1.92 % -> 2.00 (11.4 g).

`formulation: min_volume` with `safety_factor` also works. It was slower and
not lighter in tests: it lands in worse local optima.

### 5.3 Deflection-limited parts

Add `deflection_limits` on the features that must not move.

- With min_compliance they act as extra constraints.
- With min_volume they can be the only limits, but then every loaded
  feature needs one.

### 5.4 Printing

Overlapping features: a feature lying entirely inside another has no voxels
of its own (error "too small"). Let bosses stand proud of the plates they sit
on (raised screw seats). A hole whose bolt path passes through a pad or
block, or a keep-out cutting a pad or block, is reported as a tip ("drills
through", "makes an opening"). That is normal for screws through plates and
shaft openings. Through a boss or a tube it stays a warning.

A feature with no load, support or mass is not needed by the stiffness goal
and may end up unconnected. Give it at least a small force in some load
case.

Known limitations (docs/progress/improvements.md):

- `overhang_dir` together with `min_thickness_mm` keeps the volume budget, but
  the thickness rule is met only approximately: a few % of the surface ends
  up to ~0.5 mm under the minimum, mostly just above the build plate (#11,
  THEORY 17.22). Read the wall-thickness line of the report. Each iteration
  takes ~1.6x as long as with the overhang rule alone.
- A volfrac at or below the features' share is an ERROR before the run; above
  80 % of it there is a warning, and the coarse first stage is skipped (#13).
  Keep at least 1.5x the features' share.


- `min_thickness_mm: 2` (FDM, 0.4 mm nozzle).
- `overhang_dir`: the build direction, to avoid supports.
- Read the suggested orientation in the final-part report.
- Material `PLA (FDM, layer-aware)`: strength per print orientation.
- Expect the slicer's mass to be 2-6 % below the reported mass for thin
  parts (rounded extrusions, gaps in thin members).

### 5.5 Free bodies (drones, handheld devices)

Leave the load cases without supports and attach the masses (motors,
battery) with `masses`. Give thrust, torques and landing loads as forces,
torques and `g_load`. See `samples/quad_free.generate.json`.

### 5.6 Reusing a result

`--out dir` writes `design.bin`. `--warm-start dir/design.bin` starts a
changed setup from it. That is useful for small changes; it is not faster
than a fresh run for large volume changes.

## 6. How to experiment well

1. **Start coarse.** Set `voxel_size_mm` 2 with a 3-6 mm minimum, or no
   minimum, for layout studies. Go to the 2 mm minimum for the final part.
2. **Change one thing per run.** Record the setup, the final-part
   compliance, mass, safety factor and wall-thickness share for each.
3. **Report only final-part numbers** (`Final part` block,
   `final_part` in summary.json). Never use the voxel-model table for
   decisions.
4. **When a safety factor matters,** give the yield explicitly and use a
   required `safety_factor`, or check the final part with `topopt_cli check`.
5. **Sweeps.** For a volume sweep, run each volume as its own run. Designs
   differ in topology between volumes; that is expected.
6. **Look at the part.** Render it with the app's scripting (8.3) or open
   the STL. Floating pieces, missing connections and features cut by
   keep-outs show up immediately.

## 7. Diagnosing problems

| symptom | cause | fix |
|---|---|---|
| `ERROR: ... is not fully held` | a load case can rotate or slide (one hole mount = hinge) | support a second feature away from the axis, or use a bolt pattern |
| `ERROR: The features already use X % of the envelope` | volfrac below the features' share | raise volfrac or enlarge the margins |
| `ERROR: 'Lightest part within limits' needs a limit` | min_volume without stress / compliance / deflection limits or safety factor | add one |
| `WARNING: Keep-out ... cuts into ...` | overlap; the keep-out wins | move one of them |
| `WARNING: ... thinner than the minimum member thickness` | a feature's wall is thinner than `min_thickness_mm` | informational; features are kept as placed |
| `Minimum member thickness constraint ... NOT met` | design too sparse for the minimum (very low volume) | raise volfrac, or accept and check `thickness` |
| `WARNING: a feature is not connected` | a feature attached only through edges or corners | raise volfrac or use a minimum thickness |
| final-part SF much lower than the voxel table suggests | normal: surface stress > voxel-centre stress | trust the final part |
| huge peak "incl. supports and loads" | rigid support or concentrated load singularity | ignore for the safety factor; check the real joint separately |
| a run takes very long | too many voxels, a stress constraint, or min_volume | coarser voxels, fewer cases, the stiffness goal with a safety-factor search |

## 8. Other interfaces

### 8.1 Desktop app

Same model, interactive. The generate mode follows steps:

1. features;
2. space (margins, keep-outs, shape rules);
3. load cases and material;
4. voxel grid;
5. goal and limits;
6. run;
7. results and export.

The app writes and reads the same `.generate.json` files ("Project file
(save / open)"). Exports default to `Exports\<setup name>.stl` relative to
the working folder.

### 8.2 Optimize an existing part

In the app:

1. load a STEP/STL;
2. select faces;
3. add supports, forces, pressures and keep-solid / keep-void regions;
4. run.

The app saves `*.topopt.json`; run it headless with
`topopt_cli run-setup <file.topopt.json> [--export part.stl] [--h mm] [--partial-volume]`.

### 8.3 App scripting (screenshots and visual checks)

```
topopt_app.exe [--open <file.generate.json|part.stl>] [--new-generate] [--run]
               [--select-feature n] [--select-keepout n] [--active-case n] [--focus-step n]
               [--view iso|x|y|z] [--cam <yaw deg> <pitch deg>] [--hide-ui]
               [--result-view density|stress|disp|sf|thick] [--export out.stl]
               [--size W H] [--screenshot out.ppm] [--shot-iter n] [--extra-shots <prefix>]
```

- `--screenshot` renders, writes a PPM and exits. With `--run` it waits for
  the run, or for `--shot-iter` iterations.
- `--extra-shots P` then also writes `P_results`, `_stress`, `_disp`, `_sf`,
  `_thick`, `_export`, `_run` and `_ready` PPMs from the same run.
- `--open part.stl --hide-ui --cam yaw pitch` renders any STL from any side.
  Yaw 0 looks from +X, 90 from +Y; pitch 89 from above.
- The window cannot be larger than the screen.

## 9. Physics facts worth knowing

- **Safety factor** = yield / peak von Mises stress of the final part's
  surface, **excluding the voxels next to supports and loads**. There the
  rigid hold or the concentrated load makes the model's stress grow without
  bound as voxels shrink (THEORY 12.6). The bolt or pin itself needs a
  separate joint check.
- **Surface stress** is read slightly low on small curved features (about
  -11 % / -7 % / -3 % for holes 12 / 16 / 24 voxels across).
- **Stress and stiffness scale linearly with the load** (linear model): the
  load for a target safety factor is `F * SF / target`.
- **Stiffness per gram** stayed about constant over 2-12 % volume in the
  bracket study. **Strength per gram** was highest for the lightest parts.
- **Minimum thickness at very low volume fractions** (< ~3 %) holds less
  well: about 2 % of the surface under 1.67 mm at 2 % volume. Check with
  `thickness`.

## 10. Common mistakes (avoid)

1. Treating `volfrac` as infill. It is the share of the *envelope* filled
   with material.
2. Reading the voxel-model stress table instead of the final-part block.
3. Using plain `PLA` (50 MPa) as if a printed part had that strength in
   every direction.
4. Forgetting that **features are centred** on `pos_mm`, and placing
   bosses half outside where intended.
5. Assuming `size_a_mm` is along X. Check the frame table in 3.2.
6. Supporting only one hole mount (a hinge) and getting a setup error.
7. Placing a keep-out over a feature: the feature is cut.
8. Comparing compliance values from different load setups, or from the
   middle of a run.
9. Running several GPU jobs at once, or very long runs on battery power.
10. Claiming results beyond the model: no fatigue, creep, buckling, layer
    or joint strength.
