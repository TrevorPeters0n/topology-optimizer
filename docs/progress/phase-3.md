# Phase 3: free bodies (parts in flight)

**What it added**

- A load case with **no supports** is a free body: the loads accelerate the
  part, and the inertia of its masses balances them (linear and angular
  acceleration, shown in the "Ready to run?" card).
- The part is held for the analysis by three points (3-2-1) that carry no
  force, so the deformation is exactly that of the free part.
- Deflections are measured **relative to a reference feature** (automatic:
  the one carrying the most mass; choose under "Free bodies" in step 3).
- Clear errors when a free case cannot be balanced (no masses; masses on one
  line under a twist about that line).
- New sample `samples/quad_free.generate.json`: a 150 mm-class quad with no
  supports, "Punch-out" (6.97 g) and "Arm strike" (side hit on one motor).

**Validated** (`tests/test_generate_free.cpp`): accelerations exact; loads
balanced to 1e-14; a free-free beam within 0.57 % of beam theory and equal to
its half model to 4e-11; results independent of where the part is held; an
optimized symmetric free part comes out symmetric.

**Found and fixed on the way (affects every generated part)**: the exported
STL could have much less material than the optimized design where material
touched the envelope: the quad frame's export was 39 % light and twice as
flexible. Now within 2 % (volume) and 1 % (stiffness); the motor arm within
1 %; the wall bracket's safety factor went from 3.07 to 3.24.

Setup (no supports; thrust arrows, motor torque arcs, masses):

![setup](img/phase3_quad_setup.png)

Generated part:

![result](img/phase3_quad_result.png)

Displacement in 'Punch-out', relative to the flight stack (top view):

![displacement](img/phase3_quad_displacement.png)
