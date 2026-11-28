"""Zoomed side view (mean density along y) of a region of one or more density files.

Usage: python render_corner.py out.png x0 x1 z0 z1 file1.bin [file2.bin ...]
Used for the L-bracket benchmark to compare the re-entrant corner region.
"""
import struct
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out, x0, x1, z0, z1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
paths = sys.argv[6:]
fig, axes = plt.subplots(1, len(paths), figsize=(6.5 * len(paths), 6), squeeze=False)
for ax, path in zip(axes[0], paths):
    with open(path, "rb") as fh:
        assert fh.read(4) == b"TOPD"
        ver, nx, ny, nz = struct.unpack("<4i", fh.read(16))
        fh.read(8 + (24 if ver >= 2 else 0))  # h [, origin]
        rho = np.frombuffer(fh.read(), dtype="<f4").reshape((nz, ny, nx))
    side = rho.mean(axis=1)[z0:z1, x0:x1]
    ax.imshow(side, origin="lower", cmap="gray_r", vmin=0, vmax=1, extent=(x0, x1, z0, z1), interpolation="nearest")
    ax.set_title(path, fontsize=9)
    ax.set_xlabel("x [voxels]"); ax.set_ylabel("z [voxels]")
fig.tight_layout()
fig.savefig(out, dpi=110)
print("wrote", out)
