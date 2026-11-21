# Phase 5: symmetry and flat plate (2.5D)

**What it added** (step 2, "Shape rules")

- **Mirror symmetry** across X, Y and/or Z planes.
- **Rotational symmetry**, N-fold about X, Y or Z (2- and 4-fold exact on the
  voxel grid; others approximate, and said so).
- **Flat plate (2.5D)**: one outline through the thickness, for parts cut
  from sheet (or printed flat). The thickness is the envelope's (margins).
- Rules combine (the sample uses all three), about the envelope's centre or
  a custom centre; the checker warns when the features themselves do not
  follow a rule.

**Validated** (`tests/test_shape_rules.cpp`): designs come out exactly
symmetric / exactly extruded; on a symmetric problem the rule costs 0.07 %
stiffness (i.e. nothing); gradients through the grouping are exact.

**Found on the way**: a column interrupted by a boss was split in two (the
plate could differ above and below it); the rule now joins the whole column.

**Result**: `samples/quad_plate.generate.json`, the free quad as a 6 mm plate
with 4-fold and mirror symmetry: 18.3 g, safety factor 9.8, an X frame with a
centre plate and motor pods.

Setup (shape rules in step 2, g-loads and the free-body reference in step 3):

![setup](img/phase5_quad_plate_setup.png)

Result (top view):

![result](img/phase5_quad_plate_result.png)
