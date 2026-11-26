# Working through the improvement list

The list is from the full 3D test ([bracket-3d-test.md](bracket-3d-test.md),
section 5), extended by the volume study
([bracket-3d-volume-study.md](bracket-3d-volume-study.md)). This page records
what was done for each item, what was measured, and what is still open.

| # | item | status |
|---|---|---|
| 1 | Goal "lightest part that is strong enough" (safety factor 2) by default | in progress |
| 2 | Stress at feature junctions (fillets) | open |
| 3 | Build orientation suggestion (+ teardrop holes) | in progress: scoring code and test written |
| 4 | Export surface quality (terracing, seams) | open |
| 5 | Bolt-path clearance only where a bolt needs it | open |
| 6 | Coarse-to-fine speed-up | open |
| 7 | Re-check the quad perimeter rail | open |
| 8 | FDM material (strength across layers), infill-aware mass | open (from the volume study) |
| 9 | Minimum-thickness tolerance scaled with the volume fraction | open (from the volume study) |

## 1. Lightest part that is strong enough

The program already has this goal: minimum volume with a stress constraint,
validated on the L-bracket (milestone 6). It has never been run together with
the minimum-thickness rule, or on a generated 3D part.

**Experiment 1** (3D bracket, stress limit 25 MPa = 50 MPa / 2, 3 mm minimum
thickness, 1 mm voxels): **diverged.** During the penalty ramp the peak stress
approached the limit (8 -> 24 MPa). When projection and the thickness
constraint switched on (iteration 41, beta = 1), the optimizer kept removing
about 2 % of the volume per iteration while the peak stress ran to 780 MPa.

**Experiment 2** (same, without the minimum-thickness rule): **works.** After
a short overshoot when projection starts (35-41 MPa), the peak tracks the
limit (26-27 MPa) as the volume falls.

So the failure is the thickness constraint combined with minimum volume. It
switches on at the first projection step, while the design is still grey,
and scores every grey member as "too thin". One way to satisfy it is to
delete grey material, which is also what minimum volume wants, so together
they outweigh the stress limit. In the stiffness goal the fixed volume keeps
the material, which is why that combination works.

Planned fix: under minimum volume, switch the thickness constraint on only
once the projection has sharpened the design (beta >= 8).

**Second issue: voxel stress vs final part.** In the 12 % run the voxel
model's peak was 14 MPa, but the exported part's surface peak was 26 MPa.
Voxel-centre stresses sit half a voxel inside the surface (THEORY 8.3, 12).
A limit of 25 MPa in the optimizer can therefore give a final part well
above 25 MPa. Planned: after the run, compare the final part's safety factor
with the target; if it misses, rerun with the limit scaled by the measured
ratio, starting from the previous design. Each correction is reported.

**Experiment 3** (same as experiment 1, with the thickness constraint switched
on only from beta = 8, `OptSettings::lengthBetaStart`, set for minimum volume in
generated parts): **stable.** The peak voxel stress stays at the 25 MPa
limit (21-25 MPa) through every projection step, and the volume settles at
about 2.6 % of the envelope. 400 iterations (the limit; the volume was still
creeping down by ~0.01 % per iteration), 16 min.

| | result |
|---|---|
| part | 15.0 g, one piece, watertight; thickness constraint met (g = 1.00e-6) |
| optimizer's constrained stress (voxel model, keep-solid excluded) | 25.2 MPa, at the limit |
| voxel model, all voxels | 27.9 MPa (SF 1.79) |
| **exported part, surface** | **47.4 MPa, SF 1.05**, at the junction of a strut and the upper wall-bolt boss; 31.0 MPa (SF 1.6) away from keep-solid regions |

The exported part reads 1.9x the optimizer's stress at the junction (1.24x
away from it). So the goal works as an optimization, but its safety factor is
not yet what the part gets. Two pieces of work remain before it can be the
default:

- the correction loop (rerun with the limit scaled by the measured ratio);
- item #2: control the junction with the bosses, where the largest gap sits.

The trade it implies for this bracket: with solid strength and a safety
factor of 2 at the junction, the limit would have to be about 13 MPa, a part
of very roughly 12 % volume. The constraint mainly helps by placing material
where the stress is, not by making the part lighter at this load.
