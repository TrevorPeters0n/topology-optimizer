"""Summarize history.csv files written by topopt_cli --out.

Per-iteration times are measured inside the optimizer step, so their median is
robust against the machine dozing between or during iterations (which inflates
the wall-clock total printed by the CLI).

Usage: python summarize_history.py out/run1 out/run2 ...
"""
import csv
import statistics
import sys

for d in sys.argv[1:]:
    rows = list(csv.DictReader(open(d + "/history.csv")))
    sec = [float(r["seconds"]) for r in rows]
    pcg = [int(r["pcg_iters"]) for r in rows]
    med = statistics.median(sec)
    stalled = [s for s in sec if s > 3 * med]
    clean = sum(min(s, 3 * med) for s in sec)
    print(f"{d}: {len(rows)} iterations, median {med:.2f} s/iter, sum {sum(sec):.0f} s, "
          f"{len(stalled)} iterations > 3x median (max {max(sec):.1f} s), "
          f"median x iterations = {med * len(rows):.0f} s, PCG its min/median/max = {min(pcg)}/{statistics.median(pcg):.0f}/{max(pcg)}")
