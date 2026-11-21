# Plan: generate a whole part from mounts and loads

Goal: the user places the features a part must have (mounting holes with
bosses, bolt patterns, pads, tubes), says how it is loaded and how stiff or
strong it must be, and the program generates the lightest structure that
connects them. Example: a quadcopter frame from four motor mounts, a flight
stack mount and a battery, under hover, hard-landing and arm-strike cases.

Decisions taken with the user (2026-11-20):

| Question | Answer |
|---|---|
| How features are defined | built in the app from parametric shapes (no CAD needed) |
| Where material may go | automatic envelope around the features with an adjustable margin, plus keep-out shapes |
| Shape rules | all selectable: symmetry, flat plate (2.5D), printable without supports, minimum member size |
| Unsupported parts (e.g. a quad in flight) | handled properly as free bodies (inertia relief) |
| "Stiff enough" | max deflection in mm, safety factor on stress, material budget (volume % or grams), in any combination |
| Loads | forces, torques, masses under g-loads, several load cases |

Everything below reuses the existing solver, optimizer (MMA on the GPU,
minimum-volume formulation, stress constraint), final-part analysis and
export. What is new is how the design space and the loads are built, three
new kinds of physics/constraints (inertia relief, deflection limits,
design-variable mappings), and the UI.

## How it fits together

```
features + envelope + keep-outs  ──(signed distance fields)──►  voxel classes, fill fractions,
        │                                                         interface node sets
        └── loads / supports / masses on features ──────────►  Problem (forces, torques, g-loads,
                                                                  free-body balance)
rules (symmetry, 2.5D, overhang, min size) ──────────────────►  design-variable mapping / filters
goal + limits (deflection, stress, mass) ─────────────────────►  MMA constraints
                                    optimizer ──► density ──(feature SDFs)──► crisp STL + final-part check
```

### Features as signed distance fields

Every feature is a parametric shape with a position and orientation (mm):

- **Hole mount**: hole diameter, boss outer diameter, boss height, axis;
  optional counterbore. Hole = keep-void, boss ring = keep-solid.
- **Bolt pattern**: N holes on a circle or rectangle (e.g. motor 16 x 19 M3,
  flight stack 30.5 x 30.5 M3), each a hole mount, sharing one transform.
- **Pad**: flat plate of given size and thickness (mating surface).
- **Tube / rod**: cylinder or tube between two points (a fixed brace, an arm
  tube to be clamped).
- **Block**: box (generic solid region).

Each is a signed distance function, so the voxel problem is built without a
mesh: a voxel is Solid inside a feature body, Void inside a hole or keep-out,
Design inside the envelope, Outside elsewhere. Fill fractions for the
partial-volume model and the export ramps come from the same SDFs (exact,
cheap supersampling), so holes come out round in the STL.

The **envelope** is the bounding box of all features plus a margin (default
15 % of the size, adjustable per side), optionally rounded; **keep-outs** are
boxes, cylinders and spheres (battery bay, cable runs, propeller discs, the
latter added automatically from a motor mount's prop diameter).

Loads and supports attach to a feature's **interface** (hole wall, pad face,
tube surface), never to mesh face numbers, so editing a dimension keeps them.

### Loads

- **Force** on a feature: total N, spread over the interface (uniform, or a
  bearing distribution for bolt holes).
- **Torque** about a feature's axis or any axis: tangential nodal forces on
  the interface whose moment equals the torque and whose resultant is zero.
- **Mass with g-load**: a lumped mass (g) at a feature, loaded by
  m x a for each load case's acceleration (e.g. 5 g down for a hard landing).
  The part's own mass is left out at first (see Risks).
- **Supports** on a feature: bolted (all directions fixed) or pinned.

### Free bodies (inertia relief)

A frame in flight has no supports: thrust, weights and inertia balance. For a
load case without supports the program computes the rigid-body acceleration
(6 components) that balances the applied loads against the masses, adds the
resulting inertial loads, and then holds the body by a statically determinate
3-2-1 support on a reference feature. Because the loads are balanced, those
supports carry no force and the deformation is exact; only the rigid motion is
pinned. Deflections in a free load case are reported relative to the
reference feature (default: the feature with the largest mass, e.g. the
flight stack; user-selectable). The setup checker warns if a free load case
has no masses to balance against.

### Deflection limits

New constraint: displacement of a feature's interface (mean, along a chosen
direction or any direction) relative to the reference, at most d_max mm, per
load case. Gradient by one adjoint solve per constraint (K lambda = selection
vector), the same machinery as the stress constraint. Combined freely with the
stress limit and a mass limit in the minimum-volume formulation; "material
budget" also accepts grams (volume x material density).

### Shape rules (all optional)

- **Symmetry**: mirror planes and N-fold rotation about an axis. Implemented
  as a design-variable mapping (each voxel's variable is the mean over its
  symmetric images), so designs are exactly symmetric and the gradient is the
  transpose of the same averaging. The grid is aligned so mirror planes and the
  rotation axis fall on voxel boundaries; 2- and 4-fold are exact on a voxel
  grid, other N use nearest-voxel images (documented as approximate).
- **Flat plate (2.5D)**: one design variable per column along the plate
  normal; the result is an outline extruded through the thickness (CNC/laser
  cut or printed flat). Same mapping mechanism; far fewer variables.
- **Printable without supports**: the Langelaar (2016) additive-manufacturing
  filter, layer by layer along the chosen build direction (+-x, +-y, +-z), with
  its exact sensitivities; overhang limit 45 degrees (natural on a voxel grid).
- **Minimum member size**: robust formulation (eroded / nominal / dilated
  projections; the eroded design must still work), which guarantees a minimum
  strut width tied to the filter radius. Costs about 3x the solves; off by
  default. Without it, the filter radius gives an approximate minimum size.

### UI

- Welcome screen: "Optimize an existing part" (today's workflow) or
  "Generate a part from mounts".
- Feature list with Add buttons and numeric fields; selected feature shown
  highlighted with its axes; loads, supports and masses edited per feature
  and load case.
- Templates: "Quad frame" (motor count, wheelbase, motor bolt pattern, stack
  pattern, prop diameter, battery mass) and "Bracket between two bolt
  patterns", which fill in features, keep-outs, symmetry and typical load
  cases (hover, 5 g landing, arm strike).
- Envelope and keep-outs drawn transparent; margin slider.
- The "Ready to run?" checklist gains: unbalanced free load case without
  masses, features overlapping keep-outs, symmetry that the features/loads
  break, envelope too thin for the minimum member size, deflection limit on a
  reference feature.
- Project file format `topopt-generate-1` (features, envelope, rules, loads).

## Phases

Each phase ends usable, tested against something independent with tolerances
fixed beforehand (as the rest of the project), committed, and documented in
THEORY/MILESTONES.

1. **Features, envelope, keep-outs to a voxel problem.** *(Done 2026-11-20: THEORY 17, MILESTONES, `tests/test_generate.cpp`.)* SDF primitives,
   rasterization to classes and fill fractions, interface node sets, forces
   and bolted supports on features, export clipped by feature SDFs. App mode
   with numeric feature editing. Uses the existing optimizer.
   Tests: voxel volumes of each primitive vs analytic; exported hole radius
   (as `test_surface_stress` part 3); load resultants exact; a bracket between
   two bolt patterns generates and verifies.
2. **Torques and masses under g-loads.** *(Done 2026-11-20: THEORY 17.6, MILESTONES, `tests/test_generate_loads.cpp`.)*
   Tests: resultant force and moment of each load exact; torque gives zero net
   force; a cantilever under end torque vs beam theory.
3. **Free bodies (inertia relief) and the reference feature.** *(Done 2026-11-21: THEORY 17.7-17.8, MILESTONES, `tests/test_generate_free.cpp`.)*
   Tests: balanced free-free beam vs the analytic solution; a symmetric free
   body equals the clamped half model; the 3-2-1 supports carry ~0 reaction.
4. **Deflection limits and gram budgets.** *(Done 2026-11-21: THEORY 17.9, MILESTONES, `tests/test_deflection.cpp`.)*
   Tests: adjoint gradient vs finite differences (CPU reference, as
   `test_stress_opt`); L-bracket with a tip-deflection limit meets it at
   convergence; minimum volume with a deflection limit vs the dual
   compliance design.
5. **Symmetry and flat plate (2.5D).** *(Done 2026-11-21: THEORY 17.10, MILESTONES, `tests/test_shape_rules.cpp`.)*
   Tests: designs exactly symmetric / column-constant; gradients through the
   mapping vs FD; a symmetric problem solved with and without the rule gives
   the same compliance within tolerance.
6. **Minimum member size and support-free printing.** *(Done 2026-11-21 for support-free printing; the minimum-member-size guarantee was NOT confirmed, the robust option ships as experimental: THEORY 17.11-17.12, MILESTONES, `tests/test_manufacturing.cpp`.)*
   Tests: robust formulation's FD gradient; measured strut widths >= the set
   minimum on a benchmark; overhang filter FD gradient and a check that every
   solid voxel of the result is supported within 45 degrees.
7. **Templates and the quad-frame demo.** *(Done 2026-11-21: THEORY 17.13, MILESTONES, `tests/test_templates.cpp`, `samples/quad_250.generate.json`.)* Quad-frame and bracket templates,
   prop-disc keep-outs, checklist rules, docs; a 250 mm-class quad frame
   generated under hover / landing / arm-strike cases, with final-part safety
   factors and deflections reported.

Phases 1-4 give the core feature (generate a part from mounts, with real
loads and stiffness limits); 5-6 add the manufacturing rules; 7 makes it
quick to use.

## Risks and what is left out at first

- **The part's own mass** under g-loads makes the load depend on the design
  (extra sensitivity term, and in minimum volume a feedback between mass and
  load). Phase 2 uses only the lumped masses; adding self-weight is a
  follow-up once the rest works. For small printed parts carrying motors and a
  battery the frame's own inertia is usually a small share; the final-part
  check will report it.
- **Minimum volume with deflection and stress limits** converges slowly (the
  stress-limited case already needs the 0.05 move limit and 200-300
  iterations); expect similar or longer runs.
- **Rotational symmetry other than 2- and 4-fold** is approximate on a voxel
  grid; overhang angles other than 45 degrees are not offered at first.
- **Resolution vs size**: a 250 mm frame at 0.5 mm voxels is a 500 x 500 x ~40
  box (10 M voxels) but only the envelope is stored (sparse storage), and
  2.5D reduces it to one layer of design variables; a 3D frame at that size
  may need 0.75-1 mm voxels on a 6 GB GPU. The voxel-grid panel's memory
  estimate covers this.
- Manufacturing rules interact (2.5D + overhang makes overhang moot for a
  plate printed flat; symmetry + overhang needs a symmetric build direction);
  the checklist will say which combinations are redundant or conflicting.
