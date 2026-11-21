# Phase 4: deflection limits and gram budgets

**What it added**

- **Deflection limit** on any feature, per load case: "this hole may move at
  most 0.2 mm" (in any direction, or along a direction). For a part without
  supports it is measured relative to the reference feature. It is a real
  constraint of the optimization, not just a report.
- "Lightest part within limits" can now run on deflection limits alone.
- "Stiffest part" can take a **budget in grams** instead of a volume fraction.
- The results (app and CLI) list each limit with the optimized and the final
  part's deflection.
- New sample `samples/wall_bracket_light.generate.json`.

**Validated** (`tests/test_deflection.cpp`): gradients exact to ~1e-7 against
finite differences; a deflection limit gives exactly the same design as the
equivalent compliance limit; the designs end exactly at their limits.

**Found on the way**: with only deflection limits, "lightest part" will cut
off any loaded feature whose movement is not limited (its load path costs
material and no limit needs it). The checker now says so and how to fix it.

**Result**: the wall bracket limited to 0.2 mm at the load hole weighs 15.0 g
(the stiffest-part version at 15 % weighs 20.7 g); the final part deflects
0.202 mm with a safety factor of 2.91.

Setup (load hole selected; its deflection limit of 0.2 mm along -Z):

![setup](img/phase4_bracket_setup.png)

Result:

![result](img/phase4_bracket_result.png)
