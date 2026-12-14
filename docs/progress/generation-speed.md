# Generation speed: 19 minutes → 10.6 minutes, and why 1 minute is out of reach

Work from 2026-12-14. The request: generate in under 1 minute with the same
results, judged on the 3D bracket and the latest real-life test bracket
(bar-hook v5), or get as close as the hardware allows and show why it cannot
go further. Acceptance tolerances were fixed before any change:
[speed_targets.md](speed_targets.md).

Hardware: laptop RTX 3050 6 GB (20 SMs, 96-bit GDDR6), on the 65 W charger.
Measured on this machine: memory copy bandwidth 123 GB/s (theoretical 132),
FP32 3.3 TFLOP/s sustained (theoretical 10.8 at the 2.1 GHz maximum clock),
FP64 at 1/64 of FP32.

## 1. Result

| | before | now | |
|---|---:|---:|---|
| bar-hook bracket (v5, min volume, SF 2, buckling) | 1136 s | **635 s** | −44 % |
| 3D bracket (min compliance, 12 %) | 194 s | **120 s** | −38 % |

Same results, inside every tolerance fixed beforehand:

| bar-hook bracket | before | now | tolerance |
|---|---|---|---|
| expected limit | 2.05 x | 2.07 x | 1.95–2.15 and ≥ 1.96 ✓ |
| first failure | buckles, near 'Bottom bar saddle' | the same ✓ | same mode and place |
| printed mass | 17.7 g | 17.75 g | 17.17–18.23 g ✓ |
| export | watertight, 1.6 % under 2 mm | watertight, 1.603 % / 0.011 % | < 2 % / < 0.1 % ✓ |

The secondary number "the material itself would only break at" moved from
2.39 x to 2.84 x (same place, 'Top bar hook'); it was not one of the fixed
tolerances, and the limit is set by buckling at 2.07 x either way.

| 3D bracket | before | now | tolerance |
|---|---|---|---|
| final-part compliance | 30.450 / 11.282 N mm | 30.449 / 11.285 | ± 3 % ✓ |
| mass | 70.6 g | 70.6 g | ± 2 % ✓ |
| lowest final-part safety factor | 6.63 | 6.62 | 6.30–6.96 ✓ |
| export | watertight, 0.114 % under 2 mm | watertight, 0.112 % | ✓ |

All 46 tests pass.

## 2. What changed (measured first, with Nsight Systems and `TOPOPT_PROFILE=1`)

1. **Mixed-precision iterative refinement** (THEORY 3.7). Every CG iteration
   used to apply the stiffness in double precision: 9.2 ms on the bar-hook grid
   against 0.6 ms in float, because this GPU does double arithmetic at 1/64 of
   the float rate. Now the residual is computed in double and the correction
   by a float CG; the answer is judged by the double residual, so it is as
   accurate as before. Cost per solver iteration ~21 ms → ~10 ms.
2. **A cancellation-free float operator** (THEORY 3.7). Needed for 1: on thin
   plates the float product lost all digits. Each node now subtracts its own
   displacement before multiplying (rigid motions are in every element's null
   space). It also cut the thin-plate test from 64 to 20 iterations.
3. **Fused smoothing steps** (THEORY 3.7): the residual product and the
   Chebyshev update in one kernel. Same digits, 12 % less time per design
   iteration.
4. **MMA subproblem through its dual for minimum compliance** (THEORY 6.5):
   the same barrier subproblem in ~10 passes over the design instead of ~1000.
   3D bracket MMA time 31.7 → 20.0 s. Minimum volume (the bar-hook bracket)
   keeps the old solver: one run with the dual there came out at 18.47 g /
   2.19 x, outside the tolerances.
5. **Final-part checks**: the six surface-stress scans (2 load cases × 3
   variants) are one parallel pass (16.0 → 0.55 s on the 3D bracket), and the
   printed-mass estimate runs in parallel (8.9 → 2.0 s). Identical output.

Where the bar-hook bracket's 635 s go now: coarse stage 73 s (MMA updates 46 s,
solves 22 s), fine stage 498 s (buckling constraint 330 s, static and stress
solves 127 s, MMA updates 31 s), final-part check 59 s (buckling check at
0.333 mm 48 s).

## 3. Why the bar-hook bracket cannot be generated in 1 minute on this laptop

"The same results" fixes the method: the 0.667 mm grid (three voxels across
the 2 mm minimum wall; 722,600 stored nodes), the design iterations (111
coarse + 107 fine, 99 of them with the buckling constraint), and solves to the
tolerances that produce these numbers. That run needs **44,278 preconditioned
CG iterations** (counted in the log: 38,467 on the fine grid, 5,811 on the
coarse one), plus the final-part check.

One CG iteration of this solver has to move at least **556 bytes per node**
through memory at the fine level, even with perfect caching, no index maps,
and the coarser multigrid levels free:

| step | data per node (float32, 12 B per 3-vector) |
|---|---|
| 5 Chebyshev smoothing steps with a product: read x, b, d; write x, d; modulus | 5 × 64 B |
| first pre-smoothing step: read b, write d | 24 B |
| residual b − Ax: read x, b, write r; modulus | 40 B |
| restrict (read r), prolongate (read and write x) | 36 B |
| CG product q = Ap: read p, write q; modulus | 28 B |
| CG vector updates (p, x, r) | 108 B |

At this GPU's **theoretical** bandwidth (132 GB/s; measured 123 GB/s):

    fine grid:    38,467 × 556 B × 722,600 / 132 GB/s = 117 s
    coarse grid:   5,811 × 556 B × ~214,000 / 132 GB/s =  5 s
    double-precision residual checks, ≥ 1 per solve
    (710 solves × 0.97 GFLOP at the FP64 peak of 0.17 TFLOP/s) = 4 s
    -----------------------------------------------------------------
    lower bound                                           ≈ 126 s

This bound already assumes every kernel runs at 100 % of the theoretical
bandwidth, with zero launch, synchronisation or CPU time, and it leaves out
the MMA updates, filters, sensitivities and the whole final-part check
(including its buckling analysis on an 8x finer grid). It is more than twice
the 60 s target. Real code reaches about 50–70 % of bandwidth, so the
realistic floor for this method is about 180–250 s.

What would have to change to get below it, and why each changes the result:

- **Fewer design iterations.** The fine stage ends with a slow volume creep:
  the volume still fell by 4 % over its last 47 iterations. Stopping earlier
  leaves the part heavier than the 3 % mass tolerance.
- **A coarser grid.** 0.667 mm is set by the 2 mm minimum wall (3 voxels
  across). At 1 mm (the coarse stage) walls are 2 voxels thick and the
  stresses and buckling factors change.
- **Looser solves or fewer buckling evaluations.** These move the buckling
  constraint, and buckling is what sets this part's limit.
- **Fewer CG iterations per solve** (a stronger preconditioner, e.g.
  algebraic multigrid). This is the one route that keeps the results, but it
  would have to cut the iteration count by more than 2x *and* run every
  kernel at peak bandwidth just to reach 60 s for the solver alone. For
  high-contrast (solid/void) problems that would be a research project with
  no assured payoff, not a tuning step.

So **1 minute is not reachable for the bar-hook bracket on this GPU** with
the method that gives these results. A desktop GPU with ~5x the bandwidth
(e.g. 600–1000 GB/s) and full-rate double precision would bring the bound
to ~25 s and is what a sub-minute run of this part would take.

## 4. What is left, honestly

The 635 s is not the floor; the bound above is ~126 s. The gap, in order of
size, with rough estimates:

| remaining cost | now | possible | how |
|---|---:|---:|---|
| solver kernels at ~30 % of bandwidth (9.9 ms per CG iteration against an ideal 3.0 ms) | ~400 s of solves | −150 to −250 s | rewrite the matrix-free product (neighbour indices in shared memory, fewer index lookups), keep the CG scalars on the GPU (no host sync per dot product) |
| buckling vector algebra on the CPU (Lanczos and the update step run on host vectors, products uploaded and downloaded) | ~60–80 s | −50 s | move it to the GPU |
| MMA updates for minimum volume (interior point) | 77 s | −40 s | the dual subsolver, after a multi-run study shows the result does not move |
| final-part check | 59 s | −20 s | mostly the 0.333 mm buckling check, which is solver-bound like the rest |

For the **3D bracket** the same bound is only ~14 s (it has no buckling
constraint and needs ~3,000 CG iterations), so this argument does **not**
rule out 1 minute there: a faster matrix-free product, parallel surface
generation (10 s now, single-threaded) and the items above could plausibly
bring it from 120 s to around 60 s. That is a kernel rewrite of several
days, not a setting.

Logs: `Exports/speed/` (not in the repository): `*_final2.log` for the runs
above, `prof_buck.nsys-rep` for the kernel profile.
