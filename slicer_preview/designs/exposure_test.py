"""Exposure test — 6 identical cells at 100/90/80/70/60/50% of EXPOSURE_S.

One file can only have one exposure time, so dose is varied per cell with
pixel gray level (gray 230 ≈ 90%). Gray → dose isn't perfectly linear on the
LCD, so treat the winner as a starting point and confirm it with a full
print at the matching EXPOSURE_S × fraction.

Each cell, on a 1.5 mm base that is always full exposure (so dim cells
still stick to the plate):
  pins     ⌀ 0.3 0.4 0.6 0.8 1.0 mm, 5 mm tall     — under-exposure: thin pins missing/bent
  slots    0.10 0.15 0.20 0.30 0.50 mm vertical    — over-exposure: narrow slots fused (XY bleed)
  holes    ⌀ 0.4 0.6 0.8 1.2 1.6 mm horizontal     — over-exposure: holes close from the roof (Z bleed)
  bridge   6 mm span, 0.6 mm thick, 5.4 mm up      — under: sags/breaks; over: thickens downward
  cube     lattice cube standing on one corner (2 x 2 x 2 cells, Ø0.7 struts at ~35 deg): overhangs + thin struts
  ID       one letter A..F engraved 0.6 mm into the base in front of the bridge (A = 100 % .. F = 50 %)
2026-12-20 (user): the ID dot block went (hard to read), the bridge moved right, the lattice cube took its place.

Cell layout (mm, top view):        grid: col 1   col 2   col 3
  z  3      pins (x 5…21)           row 1  100%    90%     80%
  z  7–9    slot wall               row 2   70%    60%     50%
  z 12–14   hole wall
  z 15–26   lattice cube (x 3–13)  | bridge (x 15–25, z 16–18), letter (x 16–24, z 20–25) in the base
"""
import numpy as np
from geometry import implicit_piece
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from modifiers import apply_grayscale

SUPPORTS = False
EXPOSURE_S = 2.5   # 100% cell. Old film ran 2.3 s; new film is clearer, so expect the winner lower

DOSE = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
N_COLS = 3

CELL = 26.0
CELL_GAP = 4.0
BASE_H = 1.5
FEATURE_XS = [5.0, 9.0, 13.0, 17.0, 21.0]

PIN_D = [0.3, 0.4, 0.6, 0.8, 1.0]
SLOT_W = [0.10, 0.15, 0.20, 0.30, 0.50]
HOLE_D = [0.4, 0.6, 0.8, 1.2, 1.6]


def _features(x, y, z, row, col):
    """Everything above the base, in cell-local mm (y measured from base top)."""
    def box(x0, x1, y0, y1, z0, z1):
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)

    solid = np.zeros(np.broadcast_shapes(x.shape, z.shape), dtype=bool)

    # Pins
    for cx, d in zip(FEATURE_XS, PIN_D):
        solid |= ((x - cx) ** 2 + (z - 3.0) ** 2 <= (d / 2) ** 2) & (y <= 5.0)

    # Slot wall — slots run the full wall depth, from 1 mm above base to the top
    wall = box(2, 24, 0, 6, 7, 9)
    for cx, w in zip(FEATURE_XS, SLOT_W):
        wall &= ~((np.abs(x - cx) <= w / 2) & (y >= 1.0))
    solid |= wall

    # Hole wall — holes run along Z, centred 4 mm up
    wall = box(2, 24, 0, 8, 12, 14)
    for cx, d in zip(FEATURE_XS, HOLE_D):
        wall &= ~((x - cx) ** 2 + (y - 4.0) ** 2 <= (d / 2) ** 2)
    solid |= wall

    # Bridge (moved right): posts at x 15–17 and 23–25, 6 mm span, beam on top
    solid |= box(15, 17, 0, 6, 16, 18) | box(23, 25, 0, 6, 16, 18)
    solid |= box(15, 25, 5.4, 6, 16, 18)

    # Lattice cube on one corner
    solid |= _cube(x, y, z)
    return solid


# ── lattice cube standing on a corner (body diagonal vertical) ──
CUBE_A, CUBE_N, CUBE_R = 6.0, 2, 0.35            # side, cells per edge, strut radius
CUBE_C = (8.0, 20.5)                             # vertex position (x, z) on the base
FOOT_R, FOOT_H = 0.9, 0.6                        # small cone under the vertex: something to stand on


def _cube(x, y, z):
    X, Z = x - CUBE_C[0], z - CUBE_C[1]
    Y = y - FOOT_H
    s2, s3, s6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
    q = [X / s2 + Y / s3 + Z / s6, -X / s2 + Y / s3 + Z / s6, Y / s3 - 2 * Z / s6]   # cube frame, vertex at 0
    st = CUBE_A / CUBE_N
    d = [qi - np.clip(np.round(qi / st), 0, CUBE_N) * st for qi in q]                # to the nearest grid plane
    inside = [(qi >= -CUBE_R) & (qi <= CUBE_A + CUBE_R) for qi in q]
    struts = np.zeros(np.broadcast(x, z).shape, bool)
    for k in range(3):                                                               # struts along axis k
        i, j = [m for m in range(3) if m != k]
        struts |= inside[k] & (d[i] ** 2 + d[j] ** 2 <= CUBE_R ** 2)
    foot = (y <= FOOT_H) & (X ** 2 + Z ** 2 <= (FOOT_R * (1 - 0.5 * y / FOOT_H)) ** 2)
    return struts | foot


# ── engraved letter in the base ──
ENGRAVE = 0.6
LETTER_BOX = (16.0, 24.0, 19.5, 25.0)            # x0, x1, z0, z1
_RES = 0.01


def _letter_mask(ch):
    path = TextPath((0, 0), ch, size=10, prop=FontProperties(family='DejaVu Sans', weight='bold'))
    ext = path.get_extents()
    x0, x1, z0, z1 = LETTER_BOX
    sc = min((x1 - x0) / ext.width, (z1 - z0) / ext.height)
    xs = np.arange(x0, x1, _RES); zs = np.arange(z0, z1, _RES)
    XX, ZZ = np.meshgrid(xs, zs)
    # text reads normally looking down on the plate: text x -> +x, text up -> -z (toward the back)
    cx = (x0 + x1) / 2 - (ext.x0 + ext.width / 2) * sc; cz = (z0 + z1) / 2 + (ext.y0 + ext.height / 2) * sc
    pts = np.stack([(XX - cx) / sc, -(ZZ - cz) / sc], -1).reshape(-1, 2)
    return path.contains_points(pts).reshape(XX.shape)


def _base(x, y, z, mask):
    s = np.broadcast_to((x >= 0) & (z >= 0), np.broadcast(x, z).shape).copy()
    if y > BASE_H - ENGRAVE:
        x0, x1, z0, z1 = LETTER_BOX
        ix = np.clip(((x - x0) / _RES).astype(int), 0, mask.shape[1] - 1)
        iz = np.clip(((z - z0) / _RES).astype(int), 0, mask.shape[0] - 1)
        inb = (x >= x0) & (x < x1) & (z >= z0) & (z < z1)
        s &= ~(inb & mask[iz, ix])
    return s


PIECES = []
for i, dose in enumerate(DOSE):
    row, col = divmod(i, N_COLS)
    ox = (col - (N_COLS - 1) / 2) * (CELL + CELL_GAP) - CELL / 2
    oz = (row - 0.5) * (CELL + CELL_GAP) - CELL / 2

    PIECES.append(implicit_piece(CELL, BASE_H, CELL, lambda x, y, z, m=_letter_mask('ABCDEF'[i]): _base(x, y, z, m),
                                 x0=ox, y0=0.0, z0=oz))

    features = implicit_piece(CELL, 11.5, CELL,
                              lambda x, y, z, r=row, c=col: _features(x, y, z, r, c),
                              x0=ox, y0=BASE_H, z0=oz)
    if dose < 1.0:
        apply_grayscale(features, round(255 * dose))
    PIECES.append(features)
