# Generation speed: targets and acceptance (fixed 2026-12-14, before any change to the optimizer)

Request: the bar-hook bracket took 19 minutes. Get generation under 1 minute with the same
results, or as close as the hardware allows, and show why it cannot go further.

Hardware: laptop RTX 3050 6 GB (FP64 at 1/64 of FP32), on the 65 W charger.

## Reference runs (before)

| Part | Setup | Time | Result |
|---|---|---|---|
| Bar-hook bracket (the real-life test part) | samples/bar_hook_bracket.generate.json, lightest within limits, SF 2, buckling on | 1136 s | printed 17.7 g; expected limit 2.05 x, buckles first near 'Bottom bar saddle'; material breaks at 2.39 x near 'Top bar hook'; requirement met |
| 3D bracket (welcome sample) | samples/bracket_3d.generate.json, minimum compliance, 12 % | 194 s | mass 70.6 g; final-part compliance 30.45 / 11.28 N mm; lowest SF 6.63; buckling 72 x / 176 x |

## "Same result" means (tolerances fixed before running)

Bar-hook bracket, against the reference:
1. The independent final check meets the requirement: the expected limit min(strength, buckling) >= 1.96 (the program's own "met").
2. The expected limit within 5 % of 2.05 x (1.95-2.15, and >= 1.96 by 1).
3. The same first failure: buckling, near 'Bottom bar saddle'.
4. The printed mass within 3 % of 17.7 g (17.17-18.23 g).
5. The export watertight, under 2 % of the surface thinner than 2 mm and under 0.1 % thinner than 1.67 mm.

3D bracket, against the reference:
1. Final-part compliance of each load case within 3 % (Hanging 29.54-31.36, Skewed 10.94-11.62 N mm).
2. Mass within 2 % (69.2-72.0 g).
3. Lowest final-part safety factor within 5 % (6.30-6.96).
4. Export as in 5 above.

Speed changes that keep the arithmetic the same (solver precision, scheduling of the buckling
analysis) are also held to the existing test suite.

Results and the speed floor: [generation-speed.md](generation-speed.md).
