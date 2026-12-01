# Tutorial: design a stepper-motor mount from scratch

This tutorial takes you from opening Topology Optimizer for the first time to
a finished STL file you can slice and print. Along the way it explains what
every option on the screen does.

**What you will build:** a mount for a NEMA 17 stepper motor (the motor in
most 3D printers) on a 2020 aluminium extrusion:

- the motor is tilted 30 degrees and drives a belt that runs along the
  extrusion;
- the mount bolts onto the extrusion with two M5 screws and T-nuts;
- it holds the motor with its four M3 screws;
- it keeps clear of the motor's shaft, the pulley and the belt;
- it carries the belt pull and the motor's torque, and stays stiff enough
  that the belt tension does not wander;
- it has a small loop for a cable tie, to hold the motor cable.

You describe only what the part must connect, what must stay empty, and what
it must withstand. The program grows the shape in between:

![the finished part](tutorial/img/stl_a.png)

Why this example? It uses almost every tool in the program (four of the five
feature types, all three keep-out shapes, a support held in one direction
only, forces, torques, a mass, two load cases, a deflection limit, symmetry,
a weight budget and a print-orientation check), everything in it is rotated
or tilted, and the result is a part you could actually print and use.

**What you need:**

- A Windows PC with an NVIDIA graphics card. The calculations run on the
  graphics card.
- About 45 minutes. The calculation itself takes about 5 minutes on a laptop.
- Basic 3D thinking: everything is placed with X, Y, Z coordinates in
  millimetres.

**Conventions used in this tutorial:**

| Axis | Direction |
|---|---|
| X | along the extrusion, left to right; the belt runs this way |
| Y | forward, away from the extrusion's side |
| Z | up |

The extrusion's centre line is the X axis, so its 20 x 20 mm cross-section
spans Y and Z from -10 to +10, and its top face is at Z = 10.

Units: forces in newtons (N), roughly 10 N per kilogram of weight; torques in
newton-millimetres (N mm), 1000 N mm = 1 N m; masses in grams (g).

If you just want to see the finished setup, open
`samples/nema17_motor_mount.generate.json` (step 15 shows how).

---

## 1. Start the program

Start **Topology Optimizer** from the desktop shortcut. If you built it
yourself, run `build\topopt_app.exe` from the project folder. You see the
welcome window:

![welcome screen](tutorial/img/welcome.png)

There are two ways to work:

| Button | What it does |
|---|---|
| **Open a part...** | You already have a part (STEP or STL file, in millimetres) and want to make it lighter. You click its faces to say where it is held and loaded, and the program removes the material that is not needed. See section 21. |
| **Try the sample: 3D bracket** | Opens a ready "Generate a part" setup: a wall bracket with holes on three axes, a pipe to clear and two load cases. |
| **Generate a part** | You do not have a part yet. You place the features it must have (holes, plates, tubes) and the program creates the part from nothing. **This tutorial uses this one.** |
| **Example: NEMA 17 motor mount** | Opens the finished setup of this tutorial's part. |
| **Template: quadcopter frame** | A ready-made drone frame setup (section 21). |

Click **Generate a part**.

## 2. The screen

![an empty setup](tutorial/img/fresh_step1.png)

- **Left panel, "Generate a part":** describes the part, in steps 1-3:
  features, space, load cases and material. The blue box at the top always
  tells you what to do next.
- **Middle:** the 3D view. Left-drag to orbit, right- or middle-drag to pan,
  the mouse wheel to zoom. Click a feature to select it.
- **Right panel, "Optimize":** the checklist **Ready to run?** and steps 4, 5
  and 7: voxel grid, goal and limits, results. Step 6 only exists in the other
  workflow, which is why the numbers jump. **View** at the bottom sets what
  is drawn.
- **Bottom bar:** mouse hints, messages, and the *active load case*
  (explained in step 9).

Each step header has a status mark:

| Mark | Meaning |
|---|---|
| green tick | complete |
| red cross | must be fixed before you can run |
| yellow ! | a warning worth reading |
| empty circle | not checked yet |

Click a header to fold it open or shut. Most screenshots here show only the
step being discussed.

**Colours in the 3D view:**

| Colour | Meaning |
|---|---|
| blue | held (a support) |
| red | loaded |
| yellow | selected |
| grey | neither held nor loaded |
| orange arrows | forces and torques |
| purple outlines | keep-outs |
| grey box | the envelope |

**Entering values:**

- Click a box, type the number, then press **Enter** or **Tab**. The value is
  used right away; there is no "apply" button.
- Three boxes in a row are always **X, Y, Z** (left to right).
- **-** / **+** step a value.
- A long panel scrolls with the mouse wheel while the pointer is over it.
- Hover over an option to see a short explanation.

The right panel at the start:

![goal and limits of a new setup](tutorial/img/fresh_step5.png)

## 3. The face that sits on the extrusion (Pad)

Under **1. Features the part must have**, the **Add:** row has the five
feature types:

| Feature | What it is | In this part |
|---|---|---|
| **Hole mount** | one round boss with a hole through it | the two M5 screws into the extrusion |
| **Bolt pattern** | several bosses with holes: 4 on a rectangle, or N on a circle | the motor's four M3 screws |
| **Pad** | a flat rectangular plate | the face on the extrusion, the motor face |
| **Tube** | a cylinder between two points, solid or hollow | the cable-tie loop |
| **Block** | a solid rectangular block | not needed here (section 21) |

Features are always **solid** in the result and are kept exactly as you
place them. They are **centred** on their centre point: a 4 mm thick pad at
Z = 12 spans Z = 10 to 14. The program generates the material *between* the
features.

Click **Pad** and enter:

| Field | Value | Meaning |
|---|---|---|
| name | `Extrusion face` | any name |
| centre [mm] | `0  0  12` | on top of the extrusion (top face at Z = 10) |
| axis | `0 0 -1`, or press **-Z** | the direction the pad's face points: down, onto the extrusion |
| rotation about the axis [deg] | `0` | turns the pad about its axis |
| size A / size B [mm] | `18` / `70` | 18 mm across the 20 mm extrusion (Y), 70 mm along it (X) |
| thickness [mm] | `4` | |
| keep the space in front clear | ticked | nothing may grow on the face side, below the pad, where the extrusion is |

![extrusion face pad](tutorial/img/ext_pad.png)

> **Which way do size A and B go?** They lie across the axis, in directions
> the program picks from it. With the axis pointing down, A runs along Y and
> B along X. Look at the 3D view after typing, and swap the values (or use
> *rotation about the axis*) if the pad lies the wrong way.

## 4. The two screws into the extrusion (Hole mounts)

Click **Hole mount** and enter:

| Field | Value | Meaning |
|---|---|---|
| name | `T-nut screw left` | |
| centre [mm] | `-28  0  14` | 28 mm left of the middle |
| axis | `0 0 1`, or press **+Z** | the screw points down into the T-nut; the axis line is what matters |
| hole diameter [mm] | `5.5` | clearance for an M5 screw |
| boss diameter [mm] | `10` | the ring around the screw head |
| boss height [mm] | `8` | Z = 10 to 18: a raised seat for the screw head, standing proud of the pad |
| keep the bolt path clear | ticked | nothing may grow along the screw's axis anywhere, so the screw and an Allen key fit from above |

![T-nut screw](tutorial/img/tnut.png)

Then click **Duplicate**, rename the copy `T-nut screw right`, and set its
centre to `28  0  14`. **Delete** removes the selected feature.

> **Why is the boss taller than the pad?** If a feature lies completely
> inside another, it has no material of its own, and the program reports
> that it is "too small". Bosses that stand proud of their plate are normal
> design anyway: they are screw seats.

## 5. Holding the part (supports, including a one-direction support)

Each feature has a section **In load case 'Load case 1'**. It says what
happens to *this* feature in *that* load case.

1. Select **T-nut screw left**, tick **Fixed support**, and leave **X Y Z**
   ticked: the screw holds the part in every direction. Do the same for
   **T-nut screw right**.

   ![screw supports](tutorial/img/tnut_support.png)

2. Select **Extrusion face**, tick **Fixed support**, and untick **X** and
   **Y**, so that only **Z** is held. The face rests on the extrusion: it
   cannot move down into it, but sliding is left to the screws.

   ![a support held in Z only](tutorial/img/pad_support.png)

The checklist shows a red cross until there is a load. That is next.

## 6. The motor face, tilted 30 degrees (Pad)

Click **Pad** and enter:

| Field | Value | Meaning |
|---|---|---|
| name | `Motor face` | |
| centre [mm] | `0  10  48` | above the extrusion |
| axis | `0  0.866  0.5` | the face normal, tilted 30 degrees up from +Y: cos 30 = 0.866, sin 30 = 0.5. The motor body sits on this side |
| size A / size B [mm] | `42` / `42` | a NEMA 17 motor is 42 mm square |
| thickness [mm] | `5` | |
| keep the space in front clear | ticked | the motor body occupies that space |

![tilted motor face](tutorial/img/motor_face.png)

**Any direction can be an axis.** Type three numbers: the program normalises
them, so `0 1.732 1` means the same as `0 0.866 0.5`.

## 7. The motor's screws, and the motor's weight (Bolt pattern, mass)

Click **Bolt pattern** and enter:

| Field | Value | Meaning |
|---|---|---|
| name | `Motor screws (NEMA 17)` | |
| centre [mm] | `0  8.268  47` | 2 mm behind the motor face's centre (centre - 2 x axis), so the bosses stick out 4 mm on the back as screw-head seats |
| axis | `0  0.866  0.5` | the same as the face |
| rotation about the axis [deg] | `0` | |
| hole diameter [mm] | `3.4` | clearance for M3 |
| boss diameter [mm] | `7.5` | |
| boss height [mm] | `9` | |
| layout | *Rectangle (4 holes)* | the other choice, *Circle*, asks for a circle diameter and a number of holes |
| spacing A / spacing B [mm] | `31` / `31` | the NEMA 17 hole pattern |
| keep the bolt path clear | ticked | the screws and the screwdriver need the space |

Now the motor's weight. Under **Masses carried here (all load cases)** click
**Add a mass**:

- name `Stepper motor`, `350` g;
- **offset of its centre** `0  17.32  10`: the motor's centre of mass sits
  20 mm in front of the plate along its axis (20 x 0.866, 20 x 0.5).

![bolt pattern with the motor mass](tutorial/img/motor_bolts.png)

A **mass** acts in every load case and is pushed by each case's *g-load*
(step 9). A **force** acts in one load case only. The grey line under the
mass shows the force it makes in the active case: 350 g x 9.81 = 3.4 N at
1 g.

## 8. A loop for a cable tie (Tube)

Click **Tube** and enter:

| Field | Value | Meaning |
|---|---|---|
| name | `Cable-tie anchor` | |
| start / end [mm] | `-4 -18 22` / `4 -18 22` | an 8 mm long tube along X, behind the motor |
| outer / inner diameter [mm] | `9` / `4.5` | inner 0 would make a solid rod |
| keep the bore open | ticked | the cable tie threads through |

![cable-tie anchor](tutorial/img/tie.png)

## 9. Two load cases (step 3)

A **load case** is one situation the part must survive. The program designs
for all of them at once.

The next steps jump between the panel's sections: the second case must
exist before you can give it its loads. So create the cases now (step 3),
then return to step 1 for the loads.

Open **3. Load cases and material**:

1. Rename `Load case 1` to `Belt tension`. Leave its g-load at `0 0 -1`:
   gravity only.
2. Click **Add load case**, name it `Fast move`, set **weight** `0.7` and
   **g-load** `1.5  0  -1`. The printer accelerates the carriage sideways at
   1.5 g, plus gravity.

| Control | Meaning |
|---|---|
| the round dot | Makes the case **active**. The support, force and torque fields in step 1 always edit the active case (shown in the bottom bar). |
| name | free text |
| weight | how much this case counts relative to the others |
| on | untick to leave a case out of the next run without deleting it |
| x | deletes the case |
| g-load [g] | appears when the setup has masses. The acceleration, in g, that pushes every mass in this case (X, Y, Z). Resting: `0 0 -1`. **1 g down** resets it. |

![two load cases](tutorial/img/cases.png)

**Each load case needs its own supports.** Make **Fast move** active, go back
to step 1, and repeat the three supports from step 5. The two screws get
X Y Z; the extrusion face gets Z only.

## 10. The loads (force, torque, deflection limit)

Make **Belt tension** active. In step 1:

1. Select **Motor screws (NEMA 17)** and enter:
   - **force [N]** `80  0  0`: the belt pulls the motor toward +X with about
     80 N (both belt strands).
   - **torque [N mm]**: type `450` into the middle box, then press **about
     the feature axis**. It becomes `0  389.7  225`: a 450 N mm (0.45 N m)
     holding torque about the motor's own tilted axis. Torque follows the
     right-hand rule: thumb along the axis, fingers show the turn.
   - **deflection limit**: tick it; **mm** `0.05`; **measured** *along a
     direction*; **direction** `1 0 0`. The motor may move at most 0.05 mm
     in the belt's direction, so the belt tension stays steady. The other
     choice, *in any direction*, limits the total movement.

   ![belt load, torque and deflection limit](tutorial/img/belt_load.png)

2. Select **Cable-tie anchor** and enter **force [N]** `0  -5  -5`: a
   tugged cable.

   ![cable pull](tutorial/img/tie_load.png)

   > **Every feature should carry something.** A feature with no force,
   > support or mass is not needed by the stiffness goal, and the program
   > may leave it unconnected. That is why the anchor gets a small force.

3. Make **Fast move** active, select **Motor screws**, and give it the same
   torque (`450`, then **about the feature axis**). The motor's 350 g, pushed
   at 1.5 g sideways by the case's g-load, does the rest.

   ![fast move](tutorial/img/fast_move.png)

## 11. Space and keep-outs (step 2)

Open **2. Space around the features**.

**Margins.** Material may only grow inside a box around the features: the
*envelope*, the grey box. The margins enlarge it.

- **margin, all sides [mm]:** `6`.
- **per side:** set **-Z** to `0`. Nothing may grow below the extrusion's top
  face.

A larger envelope gives more freedom (often a lighter part) but takes longer
to calculate.

**Keep-outs** are regions that must stay empty. Click **Add keep-out** four
times and set:

1. **Extrusion 2020.** *Box*, centre `0 0 0`, axis `1 0 0`, size A `20`, size
   B `20`, size along the axis `160`. The extrusion itself.

   ![box keep-out](tutorial/img/ko_box.png)

2. **Motor pilot and shaft.** *Cylinder*, centre `0 4.804 45` (6 mm behind
   the motor face's centre), axis `0 0.866 0.5`, diameter `23`, length `22`.
   The motor's centring collar and shaft need a hole through the plate.

   ![cylinder keep-out](tutorial/img/ko_cyl.png)

3. **Pulley and belt.** *Sphere*, centre `0 -3.856 40` (16 mm behind the
   face), diameter `26`. The GT2 pulley on the shaft, with room for the belt
   to wrap around it.

   ![sphere keep-out](tutorial/img/ko_sphere.png)

4. **Belt path.** *Box*, centre `0 -3.856 40`, axis `1 0 0`, **rotation about
   the axis** `30`, size A `10`, size B `24`, size along the axis `200`. The
   belt runs along X in the pulley's tilted plane, so the box is turned 30
   degrees about X to match it.

   ![rotated belt keep-out](tutorial/img/ko_belt.png)

Keep-outs **win over features**: the shaft cylinder cuts a hole through the
motor face. That is exactly what we want here. The checklist notes it as a
blue tip (step 14).

**Shape rules (optional):**

| Rule | Meaning |
|---|---|
| **Mirror-symmetric across the plane X / Y / Z** | The design is a mirror image across that plane. Tick **X**: the left and right halves match, so the same part works at either end of a belt axis, pulling either way. |
| **rotational symmetry** | The design repeats N times around an axis, e.g. 4-fold for a quadcopter frame. Not used here. |
| **flat plate (2.5D), thickness along** | One outline extruded through the thickness: a part you could laser-cut or print flat. Not used here. |
| **centre of symmetry = centre of the envelope** | The symmetry planes pass through the envelope's centre; untick to type your own centre. |

![shape rules](tutorial/img/rules.png)

## 12. Material

In step 3 choose the **material**:

1. Pick **PETG**. A stepper motor gets warm (40-50 °C), and PLA starts to
   soften around 55 °C; PETG copes better.
2. Change **yield [MPa]** from 45 to `22`. The library value is the strength
   *along* the printed lines. A printed part is roughly half as strong when
   pulled *across* its layers, and the program does not yet know your print
   orientation, so this is the safe value.

![material](tutorial/img/material.png)

- **E [MPa]:** stiffness (Young's modulus). Higher means less bending.
- **yield [MPa]:** the stress at which the material starts to give. Safety
  factors are this value divided by the computed stress.
- For PLA the library already has a ready-made safe entry: **PLA (FDM,
  across layers)**, 25 MPa.

## 13. Voxel grid and goal (steps 4 and 5)

The program divides the envelope into small cubes, **voxels**, and decides
for each one whether it is material or empty.

**4. Voxel grid:**

![voxel grid](tutorial/img/voxels.png)

- **voxel size [mm]:** leave it at 1. The minimum member thickness below
  refines it automatically to 0.667 mm, so every member is at least three
  voxels thick. Half the voxel size means 8 times the voxels: more memory and
  time.
- **Grid / Envelope / GPU memory:** how big the calculation is. Keep the
  memory comfortably below your graphics card's.
- **export detail:** the exported surface is built at the voxel size divided
  by this. 2x is smooth; 3x is smoother and makes a larger file.

**5. Goal and limits:**

Set **budget in grams instead** to `25`. Leave the rest.

![goal and limits](tutorial/img/goal.png)

| Option | What it does | Here |
|---|---|---|
| **goal** | **Stiffest part at a given volume**: the stiffest shape for a material budget. **Lightest part within limits**: the least material that keeps a stress limit, a compliance limit and/or the deflection limits. | stiffest |
| **required safety factor** | Finds the **lightest** part whose safety factor reaches this number, by repeating the calculation at different material budgets. | off; see below |
| **volume fraction [-]** | Material budget as a share of the envelope; features count towards it. | replaced by grams |
| **budget in grams instead** | Material budget as a mass of the chosen material. The note under it compares it with the whole box (6.5 % here). The run counts only the space actually available, without keep-outs and bolt paths, and reports 8.2 %. | `25` g |
| **compliance limit** | Lightest-part goal: stiffness requirement per load case. | not used |
| **filter radius [mm]** | Smallest detail; set by the minimum thickness. | automatic |
| **minimum member thickness [mm]** | No generated member thinner than this. 2 mm prints reliably with a 0.4 mm nozzle. | 2 |
| **coarse-to-fine (faster)** | The first part of the calculation runs on coarser voxels; about twice as fast, same part. | on |
| **printable without supports**, **build** | Every overhang is at most 45 degrees from the build direction. | off; see below |
| **optimizer** | MMA (default) or OC (older, simpler). | MMA |
| **stress constraint**, **limit** | Holds the stress below a limit during the calculation. | not used |
| **max iterations**, **preview every N** | Upper limit on design steps; how often the view refreshes. | defaults |

**Why not "required safety factor"?** For this motor's loads, even the
lightest part the features allow is far stronger than needed. The safety
factor ends near 9 (step 17). The real limits are the stiffness (the 0.05 mm
belt-direction limit) and a sensible weight. On a heavily loaded part, such
as a shelf bracket, ticking it with `2` finds the lightest part that is
strong enough, and the volume fraction becomes the first guess.

**Why not "printable without supports"?** In a test with this part it did
not work well together with the 2 mm minimum thickness: the budget and the
minimum thickness were not both met. It is noted as an open problem. The
results still suggest a good print orientation (step 17).

## 14. Check the setup

Open **Ready to run?**:

![ready to run](tutorial/img/ready.png)

**"All checks passed"** means:

- every load case holds the part;
- no feature is too small for the voxels;
- the budget is larger than the features.

The blue **tips** confirm what we intended: the screws drill through their
plates, and the shaft cylinder makes an opening in the motor face. A
**yellow warning** would point at something likely to be a mistake. A **red
error** keeps the **Generate part** button grey until it is fixed.

## 15. Save the project

Open **Project file (save / open)** at the bottom of the left panel. Type a
file name ending in `.generate.json`, e.g. `my_motor_mount.generate.json`,
and click **Save project**.

**Open project...** loads a saved setup. The finished setup of this tutorial
is `samples/nema17_motor_mount.generate.json`.

Your setup in the 3D view, from the front and the back:

| | |
|---|---|
| ![setup front](tutorial/img/setup3d.png) | ![setup back](tutorial/img/setup3d_back.png) |

## 16. Generate

Press **Generate part**: the big blue button at the bottom of step 5. Scroll
the right panel down if you cannot see it.

![while it runs](tutorial/img/running.png)

- **Pause / Stop:** pause, or stop and keep the current design.
- **Optimizing (coarse voxels):** the faster first stage. "Optimizing" alone
  is the fine stage.
- **Iteration, Compliance, Volume fraction:** compliance is how much the
  part gives under its loads; lower is stiffer.
- **Change, p, beta:** the program sharpens the design step by step. The
  compliance can rise during this; that is expected.

The 3D view shows the shape forming: a soft cloud first, then crisp struts.
This part took about **5 minutes** on a laptop GPU, including the final
check.

![finished](tutorial/img/final_run.png)

"Finished" with a reason (e.g. objective plateau) means the design stopped
improving.

## 17. Results

![results](tutorial/img/final_results.png)

- **minimum safety factor:** the value you want to reach (default 2); the
  numbers are coloured against it.
- **First table:** a quick check on the voxel design. Rough; trust the
  second table.
- **Material:** 25 g of PETG at 100 % density.
- **Print with +Z up:** the suggested orientation, standing on the extrusion
  face. 8.8 % of the surface needs support, mostly under the motor plate.
  Hover for the other directions.
- **Final part (smooth surface):** the numbers to trust, calculated on the
  exported shape.
  - **peak vM:** the highest stress;
  - **safety factor:** 8.7 in "Belt tension" and 20 in "Fast move";
  - **incl. supports and loads:** the peak right at the held and loaded
    surfaces. There the model's rigid hold creates a stress that is not
    real, so it is shown but not used.
- **deflection of:** the motor moves 0.031 mm along the belt, inside the
  0.05 mm limit.
- **Wall thickness:** 10 % of the generated surface is under 2 mm (orange).
  Almost all of it is 1.5-2 mm, struts that came out slightly thinner than
  the minimum after smoothing. That still prints as at least three lines with
  a 0.4 mm nozzle. Only 0.2 % of the whole surface is under 1.5 mm. Light
  designs show this more; it is an open item.

**show** changes the 3D view's colouring:

| von Mises stress | displacement |
|---|---|
| ![stress](tutorial/img/final_stress.png) | ![displacement](tutorial/img/final_disp.png) |

| safety factor | wall thickness |
|---|---|
| ![safety factor](tutorial/img/final_sf.png) | ![wall thickness](tutorial/img/final_thick.png) |

- **von Mises stress:** red is the most stressed. Here, the struts that carry
  the belt pull into the screw seats.
- **displacement:** how far each point moves (coloured, not exaggerated).
- **safety factor:** blue above 4, green 2, red 1 or less.
- **wall thickness:** thin walls in warm colours.
- **load case:** which case is shown.
- **scale max:** fixes the colour scale.

## 18. Export the STL

Scroll to **Export** at the bottom of the results:

![export](tutorial/img/final_export.png)

- **Path:** the file to write, suggested as `Exports\<setup name>.stl`
  (`Exports\generated_part.stl` for a setup that was never saved). The
  `Exports` folder is created next to where the program runs:
  - the project folder when you start it from there;
  - `%LOCALAPPDATA%\Programs\Topology Optimizer\samples\Exports` when you
    start it from the desktop shortcut.

  Type a full path, e.g. `C:\Users\you\Documents\motor_mount.stl`, to save it
  elsewhere.
- **smoothing passes:** how much the generated surface is smoothed (default
  10). Feature surfaces such as holes and plates stay exact.
- **Export STL:** writes the file and checks the part again. "Wrote ..."
  confirms it.

### Where will it fail?

At the top of the results, **Expected failure** says in one line how much
the part holds: "Holds about 2.09 x the loads: 205 N = 20.9 kg". Below
that it says what gives way first:

- **BUCKLING:** a squeezed member folds;
- **BREAKING:** the material breaks.

It also says where, by the nearest feature and coordinates. In the 3D view
a red ring marks where it folds and an orange one where it breaks; untick
**show where in the 3D view** to hide them. The same text heads the
`_print.txt` notes written with the export.

### Will it buckle?

Thin members that are squeezed can bow out sideways and fold long before
the material breaks, the way a ruler pressed end to end does. After each
run the program checks this on finer voxels. Under the safety factor in
the results it says one of:

- **Buckling: does not buckle**, or **after the material limit** (green):
  strength decides.
- **Buckling comes first** (orange, or red below the required safety
  factor): the part is predicted to fold at about F x the loads, at the
  spot given.

When buckling comes first, F becomes the part's safety factor. The search
for the lightest part with the required safety factor then adds material
until the part neither breaks nor folds.

The check is for a perfect part. A real print folds somewhat earlier,
often 10-30 %. A larger **minimum thickness** helps most: a strut's
buckling load grows with its thickness to the fourth power.

### Which side goes on the build plate

A printed part is weaker across its layers than along them, so the way
up matters. Under **Print orientation** in the results the program offers
two orientations, chosen among all angles:

- **easiest:** the least support that still reaches the required safety
  factor;
- **strongest:** the highest safety factor, whatever support it needs.
  This is often a tilted angle.

Each line gives the support share, the safety factor printed that way and
the predicted breaking load ("breaks at about 4.1 x the loads"). Click
**easiest** or **strongest** to show it in the 3D view. An orange grid
appears under the part, with an arrow pointing up and the label "BUILD
PLATE: this side down". That side of the part goes on the plate.

**Export STL** also writes print-ready copies next to the part:

- `<name>_print_easiest.stl` and `<name>_print_strongest.stl`: the part
  already turned that way, standing on the plate (lowest point at z = 0,
  layers building up along Z);
- `<name>_print.txt`: both orientations, their predicted strength, and
  these slicer steps.

**OrcaSlicer:**

1. Import the `_print_` file (File > Import > Import 3MF/STL/STEP/SVG/OBJ/AMF...).
   Orca keeps the file's orientation and drops the part onto the plate.
2. Don't use **Auto orient** or **Lay on face**. Both turn the part, and
   the strength numbers hold only for the orientation in the file.
   Sliding it around the plate or turning it about the vertical axis is
   fine.
3. A tilted part rests on a point or an edge. Turn on supports (Support >
   Enable support, type tree(auto)) and a brim (Others > Brim type: Outer
   brim only, 5-8 mm) so it can't tip over.
4. The safety factors assume solid material. For a strength test, set
   Strength > Sparse infill density to 100 %.
5. Slice and check in the preview that the layers stack the way the
   orange arrow showed.

## 19. The finished part

| | |
|---|---|
| ![part 1](tutorial/img/stl_a.png) | ![part 2](tutorial/img/stl_b.png) |
| ![part 3](tutorial/img/stl_c.png) | ![part 4](tutorial/img/stl_d.png) |

What you can see:

- **Motor face:** flat, with the four M3 holes and the opening for the
  collar and shaft.
- **Behind the motor face:** raised screw seats, and branching struts that
  carry the belt pull down to the two M5 screw seats.
- **Clear spaces:** a free channel for the pulley and the belt, the
  extrusion's slot space, and Allen-key access above the M5 screws.
- **The cable-tie loop** at the back.

**Printing and assembly:**

- **Orientation:** print standing on the extrusion face (+Z up, as
  suggested). Some support is needed under the motor plate.
- **Slicer:** PETG, 3+ walls, 0.4 mm nozzle. The part is designed as solid
  material; its 2-4 mm members are mostly walls anyway.
- **Screws:** M3 x 8-10 mm screws into the motor, from the back through the
  raised seats. Two M5 x 10 mm screws with T-nuts into the extrusion.
- **Fit check:** test the GT2 pulley and the belt routing. The keep-outs
  reserve their space, but check your pulley's size.
- **Holes:** the slicer usually prints holes slightly small; drill or ream
  them to size.

**What the program checked, and what it did not:**

- *Checked:* strength and stiffness under the two load cases, wall
  thickness, the clear spaces, and that the part is one piece.
- *Not checked:* the screw threads themselves, heat, creep under the
  constant belt pull over months, and layer adhesion (the halved yield
  covers it conservatively).

## 20. Making changes

Experiment:

- **Lighter:** lower the budget, e.g. 18 g. Each run takes a few minutes.
- **Stiffer:** tighten the deflection limit, e.g. 0.03 mm.
- **Different motor or belt:** move the motor face, change the tilt or the
  belt force.
- **Different use:** untick the mirror rule if the part will only ever be
  used at one end.

Then run again (the button now says **Generate again**) and compare the
results.

## 21. Other tools

| Tool | Where | What it does |
|---|---|---|
| **Block** | step 1 | A solid box (size A, size B, height), e.g. a mounting block or a spacer. |
| **Bolt pattern, circle layout** | step 1 | N holes on a circle (e.g. a round motor flange). |
| **Free bodies** | step 3, "deflections relative to" | A load case with no support at all, like a drone in flight, is balanced by the inertia of its masses. Its deflections are measured against a reference feature you choose. |
| **Rotational symmetry, flat plate** | step 2 | See step 11. |
| **Lightest part within limits** | step 5, goal | Least material for a stress limit, compliance limit and/or deflection limits. Slower than the stiffness goal. |
| **Required safety factor** | step 5 | Lightest part with that safety factor (several runs). |
| **Printable without supports** | step 5 | No overhang steeper than 45 degrees from the build direction. |
| **Templates** | top of the left panel | **Multirotor frame** and **Bracket between two bolt patterns**: a whole setup from a few numbers. |
| **Optimizing an existing part** | "Back to optimizing an existing part" | Load a STEP/STL. Click its faces to add supports, forces, pressures and keep-solid / keep-void regions. Then run and export. |
| **View** | right panel, bottom | Part, voxels, result, edges, box and arrows on/off; density threshold; Fit / Iso / +X / -Y / +Z camera. |
| **Command line** | | `topopt_cli generate my_part.generate.json --export part.stl` runs a saved setup without the window; `docs/LLM_MANUAL.md` describes everything. |

## 22. Glossary

| Term | Meaning |
|---|---|
| Feature | A shape that must exist (hole, plate, tube...); always solid. |
| Envelope | The box in which material may be generated. |
| Keep-out | A region that must stay empty. |
| Load case | One situation (forces, supports, g-load) the part must survive. |
| Support | Where the part is held, in some or all directions. |
| g-load | How strongly the masses are accelerated in a load case, in multiples of gravity. |
| Voxel | One small cube of the calculation grid. |
| Volume fraction | Share of the envelope filled with material. |
| Compliance | How much the part gives under its loads; lower = stiffer. |
| von Mises stress | A single number for how hard the material is loaded at a point, in MPa. |
| Yield strength | The stress at which the material starts to give. |
| Safety factor | Yield / stress. 2 means the part could carry twice the load before yielding. |
| Deflection limit | How far a feature may move under a load case. |
| Minimum member thickness | The thinnest strut or wall the program may create. |
