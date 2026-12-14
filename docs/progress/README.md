# Progress: generating a part (docs/GENERATE_PLAN.md)

One page per phase, with a short recap and screenshots of the app.

- [Phase 2: torques and masses under g-loads](phase-2.md)
- [Phase 3: free bodies (parts in flight)](phase-3.md)
- [Phase 4: deflection limits and gram budgets](phase-4.md)
- [Phase 5: symmetry and flat plate](phase-5.md)
- [Phase 6: printable without supports (and an experimental robust option)](phase-6.md)
- [Phase 7: templates and a 250 mm quad frame](phase-7.md)
- [No floating material, 2 mm minimum thickness](../THICKNESS_PLAN.md) (plan, decisions and status; numbers in MILESTONES)
- [Full 3D test: bracket with holes in three directions, with analysis and next steps](bracket-3d-test.md)
- [The 3D bracket at 2 / 4 / 6 / 8 % volume: STL files, all views, strength, FDM and infill](bracket-3d-volume-study.md)
- [About 4x faster runs, corrected safety factors, lightest part with a required safety factor](speed-and-strength.md)
- [Generation speed: 19 → 10.6 minutes on the bar-hook bracket, and why 1 minute is out of reach on this laptop](generation-speed.md)
- [Tutorial for people: design a NEMA 17 motor mount step by step](../TUTORIAL.md), the [manual for AI agents](../LLM_MANUAL.md), and [how it works (interview explainer)](../HOW_IT_WORKS.md)

**Overnight summary (phases 3-7)**: all seven phases of the plan are in.
Everything is validated against independent references with tolerances
fixed before running, except one thing: the minimum-member-size guarantee of
the erosion-robust option (phase 6) could not be shown and that option is
marked experimental. Findings that changed earlier work: the export lost
material where it touched the envelope (fixed in phase 3; every generated
part is now within ~2 % of its optimized design), and "lightest part" with
deflection limits only can cut off unlimited loads (now refused by the
checker). 30 test programs pass; nothing is pushed.
