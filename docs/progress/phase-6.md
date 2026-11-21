# Phase 6: printable without supports (and an experimental robust option)

**What it added** (step 5, "Goal and limits"; also for imported parts)

- **Printable without supports**, with a build direction (+X ... -Z): every
  bit of material rests on material below it within 45 degrees, so the part
  prints without support structures. The lowest layer of the envelope is the
  build plate.
- **Erosion-robust design (experimental)**: the design must still work when
  every member is eroded. See the caveat below.
- Checks for rule combinations that conflict (mirror across the build axis,
  rotation about another axis) or do nothing (a flat plate printed flat).

**Validated** (`tests/test_manufacturing.cpp`): the overhang filter's
gradients are exact (all six build directions); on the wall bracket, 1.8-2.2 %
of the material is unsupported without the rule and 0.00 % with it, for
1.5-3.5 % more flexibility.

**Not confirmed - needs your decision**: the robust option was meant to
guarantee a minimum member size. Its implementation matches the published
method exactly, but on the bracket it did not measurably thicken members
(thin share 6.1 % vs 5.5 %; most thin material is next to features and the
envelope, where the method has no guarantee, and the interior was already
thick enough from the filter radius). I did not tune the test until it
passed: the option is labelled experimental and promises nothing; the filter
radius is what sets member size.

Wall bracket, side view, without the rule:

![plain](img/phase6_bracket_plain.png)

With "printable without supports", build +Z (underside becomes 45-degree
slopes and arches with short legs to the plate):

![printable](img/phase6_bracket_printable.png)
