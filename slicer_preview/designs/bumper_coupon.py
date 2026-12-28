"""Bumper-lattice coupon (2026-10-26): gyroid stiffness + support-style cap release, one plate.

Approved from sketches/lattice_coupon_sketch.png (red block only), then shifted sparser for sacrificial crush pads
(a solid-sheet resin gyroid is far too stiff to act as a reusable spring). 12 cells, 4 × 3:
  columns: gyroid sheet thickness T_LIST, rows: gyroid period P_LIST
Each cell, from the build plate up:
  0.0–0.6        solid foot (adhesion), 20 × 20
  0.6–LAT_TOP    uniform gyroid (the bumper lattice under test), sides open to drain
  + GAP          air gap: the lattice tips only just catch the cap, like a support interface
  cap            1 mm solid plate, 20 × 20
ID holes through each cap: dots along the -Z edge = column (t), along the -X edge = row (period).

Tests (by feel, no scale): 1) snap each cap off: ease of removal and the underside finish (the gyroid itself is the
support interface). 2) compression: lay the detached cap back on its own block and press / drop onto it; note
bottoming out, cracks and permanent set. The cell that just doesn't bottom out sets the bumper cap lattice.
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.6
BOTTOM_EXPOSURE_S = 20.0

T_LIST = [0.2, 0.3, 0.4, 0.5]      # cols: sheet thickness mm (as modelled; expect ~14 % less after cure)
P_LIST = [4.0, 5.0, 6.0]           # rows: gyroid period mm (2026-10-26: sacrificial crush pads, ~100-1500 N)
GAP = 0.10                         # mm under the cap (2 layers): the middle of tpms_coupon_v2's 0-0.15 range

CELL, PITCH = 20.0, 24.0
FOOT_H, LAT_TOP, CAP_H = 0.6, 11.0 - GAP, 1.0
ID_R = 0.6

NX, NZ = len(T_LIST), len(P_LIST)
SIZE_X, SIZE_Z = NX * PITCH, NZ * PITCH
TOP = LAT_TOP + GAP + CAP_H


def _gyr_dist(x, y, z, period):
    """Approx. distance (mm) to the gyroid mid-surface: g / |grad g| (first order), so the sheet is T mm thick
    at every period (|g| <= c alone would make a 3 mm period ~40 % thinner than a 5 mm one)."""
    k = 2 * np.pi / period
    sx, cx, sy, cy, sz, cz = np.sin(k * x), np.cos(k * x), np.sin(k * y), np.cos(k * y), np.sin(k * z), np.cos(k * z)
    g = sx * cy + sy * cz + sz * cx
    grad = k * np.sqrt((cx * cy - sz * sx) ** 2 + (cy * cz - sx * sy) ** 2 + (cz * cx - sy * sz) ** 2)
    return np.abs(g) / np.maximum(grad, 1e-6)


def solid(x, y, z):
    col = np.floor(x / PITCH)
    row = np.floor(z / PITCH)
    u = x - (col + 0.5) * PITCH                     # cell-local, centred
    v = z - (row + 0.5) * PITCH
    in_cell = (np.abs(u) <= CELL / 2) & (np.abs(v) <= CELL / 2)

    if y < FOOT_H:
        return in_cell
    if y < LAT_TOP:
        s = np.zeros(np.broadcast(x, z).shape, bool)
        for j, t in enumerate(T_LIST):
            for i, p in enumerate(P_LIST):
                s |= (col == j) & (row == i) & (_gyr_dist(u, y, v, p) <= t / 2)
        return in_cell & s
    if y < LAT_TOP + GAP:
        return np.zeros(np.broadcast(x, z).shape, bool)
    s = in_cell & (y < TOP)
    for n in range(1, NX + 1):                      # column count along -Z
        for i in range(n):
            cx = (i - (n - 1) / 2) * 1.8
            s &= ~((col + 1 == n) & ((u - cx) ** 2 + (v + CELL / 2 - 1.5) ** 2 <= ID_R ** 2))
    for n in range(1, NZ + 1):                      # row count along -X
        for i in range(n):
            cz = (i - (n - 1) / 2) * 1.8
            s &= ~((row + 1 == n) & ((v - cz) ** 2 + (u + CELL / 2 - 1.5) ** 2 <= ID_R ** 2))
    return s


PIECES = [implicit_piece(SIZE_X, TOP, SIZE_Z, solid, x0=-SIZE_X / 2, z0=-SIZE_Z / 2)]
