# Options for generating parts faster

Written 2026-11-25 in answer to "it takes a long time to generate each part:
CPU computing? a different method? an ML predictor for the initial guess?"
Speedups marked *estimated* are not measured. They are reasoning from the
measurements below and from the literature, and each would need its own test
before being trusted.

## Where the time goes now (measured)

3D bracket, 12 % volume, 2 mm minimum thickness, laptop RTX 3050 (6 GB):

| | value |
|---|---|
| voxels | 2.06 M (0.667 mm). The 2 mm minimum forces voxels of a third of it, 3.4x more than 1 mm voxels |
| iterations | 203 = 40 (penalty ramp p 1 -> 3) + 5 x 25 (projection beta 1, 2, 4, 8, 16) + 38 (beta 32, until converged) |
| time per iteration | 2.5-3 s (two load cases: two multigrid-PCG solves plus their sensitivities) |
| total | 9 min (6 % and 8 %: 10-14 min; the 2 % run ~25 min) |

Two things follow:

- **The iteration count is set by the schedule, not by physics.** About 80 %
  of the iterations are the fixed continuation (penalty ramp, 25 iterations
  per projection step).
- **The voxel count is set by the minimum thickness.**

Both are levers, and so is reusing work that has already been done.

## A. Engineering options (no ML)

| option | how | expected gain | effort | risk |
|---|---|---|---|---|
| **Warm start from an earlier result** | Start from the closest previous design (same features, changed volume or loads), already at a later continuation stage. The program has problem fingerprints to find it. A volume sweep like the 2/4/6/8 % study would run each part from the previous one. | *2-4x for related runs*; none for a new part | small | low: the optimizer still converges and everything is checked as now |
| **Coarse-to-fine** (THICKNESS_PLAN step 6) | Run the penalty ramp and the first projection steps on 1 mm voxels, refine to 0.667 mm for the last ~60 iterations | *~2x* (3.4x fewer voxels for ~2/3 of the iterations) | medium | low-medium: the refined design must not lose the minimum thickness |
| **Shorter, adaptive continuation** | Step beta when the design has settled (change < threshold) instead of every 25 iterations; faster penalty ramp | *1.3-1.8x* | small | medium: may give slightly worse optima; measure the stiffness cost |
| **Inexact early solves** | Early iterations do not need a 1e-5 solver tolerance; tighten as the design settles | *1.1-1.4x* | small | low (the final analyses stay exact) |
| **Bigger GPU** | The solver is limited by memory bandwidth: laptop 3050 ~190 GB/s; desktop RTX 4070 ~500 GB/s; RTX 4090 ~1000 GB/s. Cloud GPUs rent by the hour. | *2.5x (4070) to ~5x (4090)* with no code change | money | none |
| **CPU instead of GPU** | | *slower*: a desktop CPU has 60-90 GB/s of memory bandwidth, 2-3x less than this laptop GPU | | not recommended |
| **Coarser minimum thickness** | A 3 mm minimum allows 1 mm voxels | 3.4x fewer voxels | none | changes the part |
| **Other methods** (level set, moving components, ...) | They change the design description, not the finite-element solve, which is the cost | ~none | large | not recommended |

The first four combine: *roughly 4-8x* together, with no new dependency, and
the validated physics and checks unchanged.

## B. Machine learning options

### B1. ML initial guess (warm start) - the one you asked about

**How it would work here.** A network takes the problem on the voxel grid
and predicts a density field. The input channels would be:

- what each voxel is (design space, feature or keep-out);
- the loads and supports;
- optionally the stresses of the fully solid envelope (one solve, ~3 s),
  which the literature finds makes predictions much better.

The optimizer starts from the prediction at a late continuation stage (p = 3,
beta 4-8) and runs perhaps 30-60 iterations instead of 200. It finishes and
checks the part exactly as now, so a bad guess costs time, not correctness.

**What the literature reports:**

- **Warm start with a generative model** (Zhang & Kim, 2024): total compute
  cut to 36-58 % of a normal run, i.e. **1.7-2.8x**, on 2D problems.
- **NITO-3D** (Nobari, Regenwetter & Ahmed, MIT, 2024): trained on about
  106-122 K optimized 3D topologies. It predicts designs roughly 2000x faster
  than the iterative solver at about 0.3 % higher compliance. With 10
  fine-tuning iterations it is about 15x faster and within 0.1 % of SIMP. Its
  problems, though, are boxes with a set of standard boundary conditions.
- **OpenTO / "Optimize Any Topology"** (2025): a model trained on 2.2 M
  structures for arbitrary boundary conditions and resolutions, which beats
  NITO + 10 steps without any optimization. I could not confirm its 3D
  results.
- **Critical review** (Woldseth, Aage, Bærentzen & Sigmund, DTU, 2022): much
  of the published work overstates what it achieves. The main failure is
  generalization: networks do well on problems like their training set and
  poorly on others. The authors recommend using ML for sub-problems (like an
  initial guess) rather than to replace the optimization. Comparisons are
  often unfair (against untuned optimizers, or ignoring training time).

**What it would take for this program:**

- **Data.** Our parts are not boxes with standard supports. They have
  arbitrary envelopes, bolt patterns, keep-outs, torques, several load cases
  and a minimum thickness, so the network needs training problems like ours.
  Estimate: 10-50 K solved examples at a coarse resolution (64^3, about
  0.26 M voxels, *~1 min each* here), i.e. *1-5 weeks of laptop GPU time*.
  The program can generate them itself: random features on random envelopes,
  run headless. Public datasets (NITO-3D, OpenTO) could pre-train the
  network, but their problem encoding differs.
- **Model.** A 3D U-Net at 64^3 fits in 6 GB with a small batch; *1-3 days*
  of training. Diffusion models (TopoDiff, NITO) do better but cost more to
  train and to sample.
- **New dependency.** PyTorch for training, and ONNX Runtime or LibTorch to
  run the model inside the app. Per the project rules I'd ask first; it is
  large.
- **Expected gain.** *1.5-3x per new part* if it generalizes to your parts,
  after weeks of setup. It multiplies with the options in A. The risk is
  generalization: a part unlike the training set gets a poor guess, and the
  run takes as long as now (or ends in a slightly different design).

### B2. "Jump ahead" from the program's own early iterations

Sosnovik & Oseledets (2017) run the first part of the optimization, then a
network maps the intermediate design to the final one, and the optimizer
continues from there. This generalizes better than B1. The network's input
already contains the physics of this exact problem, and it only has to
sharpen it. Training data comes free from every run the program has ever
done (each history gives many pairs of early and final designs). *Estimated
1.5-2.5x*, more robust than B1, less spectacular.

### B3. Not recommended

- **A neural network replacing the finite-element solve:** less accurate. The
  multigrid solver here already converges in ~10-30 iterations, and the
  project's rule that physics is validated against references would be lost.
- **Neural reparameterization** (the design described by a network instead of
  voxels): a 2025 study (Sanu, Aragón & Bessa) found it can slow convergence
  on problems like ours. No speedup.
- **Direct generation without optimization:** sub-second, but the result is
  unchecked and unvalidated. Here it would only be a preview or a warm start
  (B1).

## Recommendation

1. Do A first:
   - warm start from earlier results;
   - coarse-to-fine;
   - adaptive continuation;
   - inexact early solves.

   *Estimated 4-8x* in about a week of work, keeping every check.
2. If you want ML, start with the data pipeline: a headless generator of
   random problems like yours, recording each run's history. That data serves
   both ML options. Try B2 (jump ahead) first: it generalizes better and needs
   no extra data. Then B1 (predicted initial guess) with a 3D U-Net, measured
   against A on a fixed benchmark set (time to reach the same compliance and
   safety factor).
3. Hardware is the only option with a guaranteed gain and no risk: a desktop
   GPU is 2.5-5x faster.

## Sources

- [Woldseth, Aage, Bærentzen & Sigmund: On the use of artificial neural networks in topology optimisation (arXiv 2208.02563)](https://arxiv.org/abs/2208.02563)
- [Zhang & Kim: warm-start topology optimization with a deep generative model](https://mae.ufl.edu/nkim/Papers/paper146.pdf)
- [Nobari, Regenwetter & Ahmed: NITO-3D](https://decode.mit.edu/assets/papers/nobari_2024_nito3d.pdf)
- [NITO: Neural Implicit Fields for Resolution-free Topology Optimization (arXiv 2402.05073)](https://arxiv.org/pdf/2402.05073)
- [Optimize Any Topology / OpenTO (arXiv 2510.23667)](https://arxiv.org/html/2510.23667v1)
- [Mazé & Ahmed: Diffusion models beat GANs on topology optimization (TopoDiff, arXiv 2208.09591)](https://arxiv.org/pdf/2208.09591)
- [Sosnovik & Oseledets: Neural networks for topology optimization (arXiv 1709.09578)](https://arxiv.org/pdf/1709.09578)
- [Sanu, Aragón & Bessa: Neural topology optimization: the good, the bad, and the ugly (arXiv 2407.13954)](https://arxiv.org/html/2407.13954v1)
- [3D topology optimization using convolutional neural networks (arXiv 1808.07440)](https://arxiv.org/pdf/1808.07440)
- [Behzadi & Ilieş: Real-time topology optimization in 3D via deep transfer learning (arXiv 2102.07657)](https://arxiv.org/pdf/2102.07657)

## Results (2026-11-26 to 11-28): engineering options implemented

Benchmark: the 3D bracket at 12 % and at 4 % volume, 2 mm minimum thickness.
Each variant must pass criteria fixed before the runs:

- compliance <= 1.02 x the baseline;
- final-part safety factor >= 0.97 x;
- surface under 1.67 mm <= max(0.1 %, 1.5 x the baseline);
- one piece;
- volume within 0.5 %.

Time is GPU time without laptop-sleep gaps. Laptop timings vary between
sessions by ~5 % (a rerun of the baseline gave the identical design in 568 s
instead of 539 s), so the counts of iterations and of linear-solver (PCG)
iterations are given too.

| variant | 12 %: iterations (fine + coarse) | time | speed-up | compliance | 4 %: speed-up | compliance | pass |
|---|---|---:|---:|---:|---:|---:|---|
| baseline (fixed schedule) | 203 | 539 s | 1 | 41.05 N mm | 1 (1143 s) | 113.8 N mm | |
| adaptive projection steps | 137 | 410 s | x1.31 | -0.01 % | x1.90 | +0.35 % | yes |
| looser early solves (1e-3) | 203 (PCG -41 %) | 445 s | x1.21 | 0.00 % | x1.49 | +0.20 % | yes |
| coarse-to-fine (1 mm to beta 8) | 77 + 121 | 302 s | x1.78 | -0.93 % | x1.85 | +0.52 % | yes |
| **all three** | **58 + 70** | **190 s** | **x2.84** | **-0.71 %** | **x2.75** | +0.98 % | yes |
| warm start, 6 % from the 8 % design | 107 | 411 s | x1.98 (vs the 6 % baseline) | +0.10 % | | | yes |
| **all three + stop on a 0.1 % plateau** (instead of 0.01 %) | **32 + 70** | **133 s** | **x4.06** | -0.60 % | **x3.79** | +1.10 % | yes |

Coarse-to-fine even found slightly stiffer parts on 12 %, and every
combination left less thin surface than the baseline. The 8 % source run for
the warm start used the new defaults: x2.04.

The plateau: at beta = 32 the compliance was within 0.1 % of its final value
after ~16 iterations. The last ~25 iterations improved it by less than 0.2 %.

**Now the defaults for generated parts** (`effectiveSettings`, CLI and app):

- adaptive projection steps (`betaMinEvery` = 8);
- early tolerance 1e-3;
- 0.1 % plateau;
- coarse-to-fine when the part has at least 300 K design voxels (setting
  "coarse-to-fine (faster)" in the app, `coarse_to_fine` in the setup file,
  `--no-coarse-to-fine` on the command line).

**Overall: x3.8-4.1** on the 3D bracket (9 min -> 2.2 min at 12 %). The
small example bracket in `tests/test_speed.cpp` gains x2.4 (without the
plateau change).

**Warm start stays a CLI option** (`--warm-start design.bin`). From the 8 %
design it was no faster than a fresh 6 % run with the new defaults, because
it runs the projection steps on the fine grid.
