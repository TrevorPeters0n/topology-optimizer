# Phase 7: templates and a 250 mm quad frame

**What it added**

- **Templates** ("Start from a template" in the generate window, or
  "Template: quadcopter frame" on the welcome screen):
  - *Multirotor frame*: motors (3-8), wheelbase, motor and stack bolt
    patterns, prop size, plate thickness, masses, thrust, motor torque, hard
    landing g, arm-strike force. It sets up features, shaft and prop
    keep-outs, a flat plate with symmetry, the masses and three load cases
    (punch-out and arm strike in flight, hard landing on the motor pods).
  - *Bracket between two bolt patterns*.
- CLI: `topopt_cli generate --quad <file> --motors 4 --wheelbase 250`.

**Validated** (`tests/test_templates.cpp`): every motor count gives a valid
setup; the physics of each load case is exactly as intended (e.g. punch-out
acceleration equals (n T - M g)/M to 1e-14, torques cancel).

**Result: 250 mm quad** (the default template, 5 mm PLA plate): 53.9 g,
safety factor 8.2 (arm strike is the worst case), but 2.9 mm of motor
movement at full throttle - strong but flexible; a deflection limit on the
motor pods is the natural next step.

Open question: the thin rail along the envelope's edge between the motors
(also in phase 5's plate) may be a real stiffening ring or an edge effect of
the filter; not investigated yet.

The template's setup (welcome screen button; shape rules, cases and free-body
reference already filled in):

![setup](img/phase7_quad_setup.png)

The generated frame, coloured by displacement at punch-out (relative to the
flight stack; top view):

![result](img/phase7_quad_result.png)
