# Phase 2: torques and masses under g-loads

**What it added**

- A feature can take a **torque** (N mm, any axis; "about the feature axis"
  button) besides a force.
- Features can carry **masses** (grams, with the offset of their centre: a
  motor 14 mm above its mount). Every load case has a **g-load** (default
  1 g down) that pushes the masses; an offset mass also twists its feature.
- Forces, torques and mass loads are spread over the feature as the smallest
  nodal forces with exactly the requested force and moment.
- Torques are drawn as orange arcs, masses as a cross with an arrow along the
  g-load.
- New sample `samples/motor_arm.generate.json` (thrust + motor torque; 8 g
  landing on the motor and propeller masses).

**Validated** (`tests/test_generate_loads.cpp`): resultants exact to ~1e-13;
end torque on a beam: bending -0.37 % and torsion -0.60 % vs theory.

**Fixed on the way**: a false "lies inside keep-out" warning for a shaft
keep-out in a bolt pattern's empty centre; opening a `.json` from the
Geometry step now opens the project.

Motor arm, motor mount selected (force, torque and two masses):

![setup](img/phase2_motor_arm_setup.png)

After generating (this screenshot predates the phase-3 export fix):

![result](img/phase2_motor_arm_result.png)
