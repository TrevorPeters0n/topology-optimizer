"""Independent reference for the benchmark comparison (validation item 6).

A NumPy/SciPy transcription of the *algorithm* published as top3d
(K. Liu and A. Tovar, "An efficient 3D topology optimization code written in
Matlab", Struct Multidisc Optim 50, 2014): SIMP with E = Emin + x^p (E0 - Emin),
density filter with cone weights, OC update with move limit 0.2 and bisection
tolerance 1e-3, stop on max change < 0.01 or 200 iterations.

What this is and is not:
  * It is NOT the original top3d.m and its numbers are not "published" numbers.
  * It shares no code with the C++/CUDA implementation: assembled sparse matrix,
    double precision, sparse direct solve.  The element matrix is integrated
    numerically here as well (not copied from the C++ side).
  * Axis convention follows the C++ benchmarks: z is vertical (top3d's y).

Usage:  python top3d_port.py cantilever|mbb [nx ny nz volfrac penal rmin]
Prints one line per iteration and writes <problem>_reference.json.
"""
import json
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def hex_stiffness(nu):
    """24x24 stiffness of a unit cube, E = 1, local node m at (m&1, m>>1&1, m>>2)."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    gp = [0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)]
    K = np.zeros((24, 24))
    for xi in gp:
        for et in gp:
            for ze in gp:
                p = (xi, et, ze)
                B = np.zeros((6, 24))
                for m in range(8):
                    c = (m & 1, (m >> 1) & 1, m >> 2)
                    f = [p[a] if c[a] else 1 - p[a] for a in range(3)]
                    df = [1.0 if c[a] else -1.0 for a in range(3)]
                    dN = (df[0] * f[1] * f[2], f[0] * df[1] * f[2], f[0] * f[1] * df[2])
                    B[0, 3 * m] = dN[0]
                    B[1, 3 * m + 1] = dN[1]
                    B[2, 3 * m + 2] = dN[2]
                    B[3, 3 * m], B[3, 3 * m + 1] = dN[1], dN[0]
                    B[4, 3 * m + 1], B[4, 3 * m + 2] = dN[2], dN[1]
                    B[5, 3 * m + 2], B[5, 3 * m] = dN[0], dN[2]
                K += B.T @ D @ B / 8
    return 0.5 * (K + K.T)


def run(problem, nx, ny, nz, volfrac, penal, rmin, maxloop=200, tolx=0.01):
    E0, Emin, nu = 1.0, 1e-9, 0.3
    nele = nx * ny * nz
    nnode = (nx + 1) * (ny + 1) * (nz + 1)
    ndof = 3 * nnode

    def node(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)

    # element -> dof map
    ei, ej, ek = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    order = np.argsort((ei + nx * (ej + ny * ek)).ravel())
    ei, ej, ek = ei.ravel()[order], ej.ravel()[order], ek.ravel()[order]
    edof = np.zeros((nele, 24), dtype=np.int64)
    for m in range(8):
        n = node(ei + (m & 1), ej + ((m >> 1) & 1), ek + (m >> 2))
        for a in range(3):
            edof[:, 3 * m + a] = 3 * n + a
    iK = np.repeat(edof, 24, axis=1).ravel()
    jK = np.tile(edof, (1, 24)).ravel()

    F = np.zeros(ndof)
    fixed = np.zeros(ndof, dtype=bool)
    if problem == "cantilever":
        for k in range(nz + 1):
            for j in range(ny + 1):
                fixed[3 * node(0, j, k):3 * node(0, j, k) + 3] = True
        for j in range(ny + 1):
            F[3 * node(nx, j, 0) + 2] = -1.0
    elif problem == "mbb":
        for k in range(nz + 1):
            for j in range(ny + 1):
                fixed[3 * node(0, j, k)] = True
        for j in range(ny + 1):
            fixed[3 * node(nx, j, 0) + 2] = True
            fixed[3 * node(nx, j, 0) + 1] = True
            F[3 * node(0, j, nz) + 2] = -1.0
    else:
        raise SystemExit("unknown problem")
    free = np.flatnonzero(~fixed)

    KE = hex_stiffness(nu)

    # density filter
    rows, cols, vals = [], [], []
    rr = int(np.ceil(rmin))
    for e in range(nele):
        i, j, k = int(ei[e]), int(ej[e]), int(ek[e])
        for dk in range(-rr, rr + 1):
            for dj in range(-rr, rr + 1):
                for di in range(-rr, rr + 1):
                    i2, j2, k2 = i + di, j + dj, k + dk
                    if not (0 <= i2 < nx and 0 <= j2 < ny and 0 <= k2 < nz):
                        continue
                    w = rmin - np.sqrt(di * di + dj * dj + dk * dk)
                    if w > 0:
                        rows.append(e)
                        cols.append(i2 + nx * (j2 + ny * k2))
                        vals.append(w)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(nele, nele))
    Hs = np.asarray(H.sum(axis=1)).ravel()

    x = np.full(nele, volfrac)
    xPhys = x.copy()
    history = []
    loop, change = 0, 1.0
    while change > tolx and loop < maxloop:
        loop += 1
        Ee = Emin + xPhys ** penal * (E0 - Emin)
        sK = (KE.ravel()[None, :] * Ee[:, None]).ravel()
        K = sp.csc_matrix((sK, (iK, jK)), shape=(ndof, ndof))
        K = (K + K.T) * 0.5
        U = np.zeros(ndof)
        U[free] = spla.spsolve(K[free][:, free], F[free])
        Ue = U[edof]
        ce = np.einsum("ei,ij,ej->e", Ue, KE, Ue)
        c = float(np.sum(Ee * ce))
        dc = -penal * (E0 - Emin) * xPhys ** (penal - 1) * ce
        dv = np.ones(nele)
        dc = H @ (dc / Hs)
        dv = H @ (dv / Hs)
        l1, l2, move = 0.0, 1e9, 0.2
        while (l2 - l1) / (l1 + l2) > 1e-3:
            lmid = 0.5 * (l1 + l2)
            xnew = np.maximum(0, np.maximum(x - move, np.minimum(1, np.minimum(x + move, x * np.sqrt(-dc / dv / lmid)))))
            xPhys = (H @ xnew) / Hs
            if xPhys.sum() > volfrac * nele:
                l1 = lmid
            else:
                l2 = lmid
        change = float(np.max(np.abs(xnew - x)))
        x = xnew
        history.append(c)
        print(f"It.:{loop:4d} Obj.:{c:12.6f} Vol.:{xPhys.mean():6.4f} ch.:{change:6.4f}", flush=True)

    # compliance of the final design (the loop reports the pre-update design)
    Ee = Emin + xPhys ** penal * (E0 - Emin)
    sK = (KE.ravel()[None, :] * Ee[:, None]).ravel()
    K = sp.csc_matrix((sK, (iK, jK)), shape=(ndof, ndof))
    K = (K + K.T) * 0.5
    U = np.zeros(ndof)
    U[free] = spla.spsolve(K[free][:, free], F[free])
    cfinal = float(F @ U)
    out = {
        "problem": problem, "nx": nx, "ny": ny, "nz": nz, "volfrac": volfrac, "penal": penal, "rmin": rmin,
        "iterations": loop, "first_objective": history[0], "last_logged_objective": history[-1],
        "final_objective": cfinal, "volume": float(xPhys.mean()),
        "grayness": float(np.mean(4 * xPhys * (1 - xPhys))), "history": history,
    }
    with open(f"{problem}_reference.json", "w") as fh:
        json.dump(out, fh, indent=1)
    # raw float32, element order e = ei + nx*(ej + ny*ek): read directly by tests/test_topopt.cpp
    xPhys.astype(np.float32).tofile(f"{problem}_reference_density.f32")
    print(f"final objective {cfinal:.6f}, volume {xPhys.mean():.4f}, iterations {loop}")


if __name__ == "__main__":
    a = sys.argv[1:]
    prob = a[0] if a else "cantilever"
    nx, ny, nz = (int(a[1]), int(a[2]), int(a[3])) if len(a) >= 4 else (60, 4, 20)
    vf = float(a[4]) if len(a) >= 5 else 0.3
    pen = float(a[5]) if len(a) >= 6 else 3.0
    rm = float(a[6]) if len(a) >= 7 else 1.5
    run(prob, nx, ny, nz, vf, pen, rm)
