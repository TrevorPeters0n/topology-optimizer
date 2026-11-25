# Plan: no floating material, and nothing thinner than 2 mm

**Status (2026-11-25): steps 1-5 done** (THEORY 17.14-17.17, MILESTONES);
step 6 (coarse-to-fine) not done. The geometric constraint met the criterion
(0.000 % of the surface under 2 mm minus one export step, no stiffness cost on
the wall bracket); the robust option stays experimental.

Requested 2026-11-24 after the quad-frame results (docs/progress/phase-7.md).

## What is actually there (measured before planning)

| result | pieces in the exported STL | islands in the optimized voxel design |
|---|---|---|
| `quad_250` (template, 1 mm voxels) | 29: the frame + 28 pins, 0.3 x 0.3 mm across, through the plate, 0.1-0.24 mm^3 each, all 9-10 mm from a motor centre | (not saved) |
| `quad_plate` (phase 5) | 5: the frame + 4 such pins | 17: the frame + 16 single-voxel columns (6 voxels each) |
| `quad_free`, `wall_bracket_light` | 1 | - |

Where the islands sit, the filtered density reads like this (mid layer, 1 mm
voxels, next to a motor pod):

```
0.12 0.14 0.40 0.57 0.41 0.85 1.00
0.15 0.41 0.58 0.41 0.30 0.76 0.86
0.39 0.59 0.42 0.59 0.69 0.66 0.37
```

A diagonal chain of voxels just above 0.5: a member one voxel wide running at
45 degrees. The finite-element model treats voxels that share only an edge as
connected (they share nodes), so the optimizer believes this "strut" carries
load; geometrically the voxels only touch along edges, so the export breaks it
into separate pieces (and, where it meets a boss's exact surface, into
0.3 mm pins). **Both reported problems have one root: members thinner than the
grid can represent.** A real minimum thickness removes most of the floating
material; a connectivity rule is still needed as a guarantee.

## Part A: floating material

### A1. Connectivity rule inside the optimization (the user's request)

After every design update, label the material (physical density >= 0.5 plus
the features) into **face-connected** pieces - pieces touching only along an
edge or corner count as separate, because that is what prints - and set the
design variables of every piece that holds no feature to zero before the next
analysis.

Where it belongs computationally: **right after the new physical density is
computed (filter + projection of the MMA update), before the next finite-
element solve**, so no solve is ever spent on floating material and the
optimizer's next gradient already sees the cleaned design. Cost: one
flood-fill over the voxels on the CPU, about 10-50 ms against 0.7-3.5 s per
iteration (1-3 %); no GPU work needed.

When it is switched on: **only once the projection has reached its final
sharpness** (the last continuation stage). Before that the design is grey and
"connected at 0.5" means little; removing grey material then would fight the
optimizer while it is still finding the load paths. In the final stage the
design is nearly black and white, and removal is a small correction MMA
absorbs. If removal keeps happening (the optimizer re-grows the same piece),
it is reported - that is the signature of a sub-voxel member, which Part B
prevents.

What it never removes: features. A feature that ends up in its own piece is
reported as an error ("not connected to the rest of the part"), not deleted.

### A2. Export safety net

The exported mesh is checked for pieces not connected to the main one; pieces
below a small volume (the 0.3 mm pins) are dropped and counted in the report;
anything larger that holds a feature is reported, never silently dropped.

## Part B: nothing thinner than 2 mm

### The two options you proposed

**Option 1 - generate, cut out thin sections, re-run, repeat.** Not
recommended as the main method:

- Each round is a full optimization (10 minutes for the quad frame) and
  there is no guarantee the loop ends: cutting a thin member removes a load
  path, and the re-run is free to grow a new thin member somewhere else.
- Cutting members out of an optimized design without re-optimizing weakens it
  by an unknown amount, and the re-run does not know why the member was there.
- Whether a region is "thinner than 2 mm" is decided on voxels, so the cut
  itself is only as fine as the grid.

It is useful in one role: a final check that measures the exported part and
reports (or trims) the few remaining sub-voxel slivers - that is A2 above.

**Option 2 - never generate anything thinner than 2 mm.** Recommended. Your
question, whether that thickens members or creates new joints: it thickens or
removes, it does not add joints. A member the optimizer would have made thin
is either made 2 mm wide (costing material, so other members get thinner or
disappear) or dropped. Designs become simpler - fewer, thicker members - and
at the same mass somewhat less stiff (typically 5-15 % in the literature).
Junctions are already thick and are not affected. Holes smaller than 2 mm
would also close if the rule covered gaps; it covers solid members only (decided).

### How to enforce it

1. **Measure first, so the result can be trusted.** The phase-6 attempt
   (robust formulation) failed partly because its thickness measure was
   unreliable on voxels. New measure: voxelize the *exported STL* at 0.1 mm and
   compute the local thickness (largest inscribed sphere through each point) -
   that is what a slicer sees. It also runs on the current results, giving the
   "before" numbers.
2. **Geometric length-scale constraint** (Zhou, Lazarov, Wang & Sigmund 2015):
   at the centre line of every member (where the filtered density has zero
   gradient) the filtered density must exceed the "eroded" threshold, which is
   only possible if the member is at least the minimum width. One extra
   optimization constraint, **no extra finite-element solve**, works with every
   goal and rule already in place. The filter radius is set from the minimum
   size so the two are consistent.
3. **The design-space boundary**: today the filter is renormalised at the
   envelope's faces, which makes thin skins along those faces cheap (90 % of the
   thin material found in phase 6 sat there). The envelope's outside will count
   as empty for the filter in the directions where the part may not reach the
   face (for a flat plate: in-plane only, so the plate keeps its full
   thickness).
4. **Compare against the existing robust option** on the same measure, and
   keep the one that meets the criterion (possibly both).
5. **Grid resolution (decided: auto-refine)**: 2 mm must span enough voxels
   to be represented. At 1 mm voxels a 2 mm member is two voxels across, which
   is exactly where the current artifacts come from. The voxel size is set to
   at most a third of the minimum (0.67 mm for 2 mm) automatically, and the
   voxel-grid panel says so. Cost: (1 / 0.67)^3 = 3.4x the voxels, about 3.5x
   the time and memory (the quad frame: ~35 minutes and ~0.5 GB of GPU memory
   instead of 10 minutes).

   *Varying voxel sizes (fine only where needed) were considered and not
   chosen*: where thin members appear is not known in advance (anywhere in the
   design space, not only near features), so the fine regions would have to
   follow the design during the run (remeshing); and the GPU multigrid solver,
   sparse storage, density filter, symmetry groups and export all assume one
   uniform grid, so mixed sizes need hanging-node constraints and a new solver
   and filter - a research project, not a feature. **Coarse-to-fine** gets most
   of the benefit instead (step 6 below): optimize at 1 mm to find the layout,
   then continue on the fine grid from that result, where the 2 mm rule is
   enforced. Most iterations run coarse, so a run should take roughly half the
   time of an all-fine run.

Why the geometric constraint over the alternatives:

| method | extra cost | guarantee | notes |
|---|---|---|---|
| filter radius only (today) | none | none (projection sharpens thin members) | what produced the islands |
| robust formulation (phase 6) | small | in theory; not shown in our test | eroded design must work; weak at the boundary |
| **geometric constraint** | **one constraint, no solve** | **direct on member centres** | needs the boundary fix (3.) |
| morphological (open-close) filters | moderate | yes | known to make the optimizer unstable |
| option 1 loop | n full runs | none | see above |

### Validation (tolerances fixed before running, as for every phase)

- Gradient of the new constraint vs finite differences (CPU reference) and
  GPU vs CPU, as for the stress and deflection constraints.
- Quad frame and wall bracket with a 2 mm minimum: the exported STL has no
  point thinner than 2 mm by the 0.1 mm local-thickness measure, except within
  one export step of feature surfaces and sharp edges; the export is one piece;
  compliance cost vs the unconstrained design reported.
- Connectivity: a constructed design with an island loses exactly the island;
  a feature on its own is reported, not removed; the export of every sample
  is one piece.

## Order of work

1. Thickness measure on exported STLs + "before" report of all samples.
2. Connectivity rule (A1) and export safety net (A2), with tests.
3. Boundary handling for the filter.
4. Geometric length-scale constraint, gradient tests, then the end-to-end
   criteria above; comparison with the robust option.
5. UI: "minimum member thickness [mm]" in step 5, 2 mm by default and saved
   with the project (replacing the experimental option if the constraint
   wins); a thickness check in the results; a thickness colour view; docs and
   progress page with screenshots.
6. Optional speed-up: coarse-to-fine (1 mm layout, then the fine grid with the
   2 mm rule). Kept only if its result meets the same criteria as an all-fine
   run, with the time saving measured.

## Decisions (2026-11-24)

| question | answer |
|---|---|
| voxel size too coarse for the minimum | auto-refine to <= 1/3 of the minimum (variable voxel sizes considered, see 5.) |
| gaps and holes too? | no: solid members only |
| features thinner than the minimum (e.g. 1.4 mm boss walls) | warn, leave as placed |
| fixed or a setting | setting "minimum member thickness", 2 mm by default, per project |
