"""Render density fields as side views (mean along y) for a qualitative check.

Usage: python render_density.py out.png file1 [file2 ...]
  *.bin : CLI density file (format in src/core/project_io.h)
  *.f32 : raw reference density; dimensions are taken from the matching *_reference.json
"""
import json
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    if path.endswith(".bin"):
        with open(path, "rb") as fh:
            assert fh.read(4) == b"TOPD"
            ver, nx, ny, nz = struct.unpack("<4i", fh.read(16))
            (h,) = struct.unpack("<d", fh.read(8))
            if ver >= 2:
                fh.read(24)  # origin (version 2)
            rho = np.frombuffer(fh.read(), dtype="<f4")
    else:
        meta = json.load(open(path.replace("_density.f32", ".json")))
        nx, ny, nz = meta["nx"], meta["ny"], meta["nz"]
        rho = np.fromfile(path, dtype="<f4")
    return rho.reshape((nz, ny, nx)), (nx, ny, nz)  # e = ei + nx*(ej + ny*ek)


paths = sys.argv[2:]
fig, axes = plt.subplots(len(paths), 2, figsize=(13, 3.6 * len(paths)), squeeze=False)
for row, path in enumerate(paths):
    rho, (nx, ny, nz) = load(path)
    side = rho.mean(axis=1)                 # (nz, nx): view along y
    top = rho.mean(axis=0)                  # (ny, nx): view along z
    for ax, img, name in ((axes[row][0], side, "side view (mean along y)"), (axes[row][1], top, "top view (mean along z)")):
        ax.imshow(img, origin="lower", cmap="gray_r", vmin=0, vmax=1, aspect="equal")
        ax.set_title(f"{path}\n{nx}x{ny}x{nz}, {name}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=110)
print("wrote", sys.argv[1])
