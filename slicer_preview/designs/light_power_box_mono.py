"""Light power box in ONE piece, printed standing on its pot face (user, 2026-12-24): no tray / box joint, small layers.

Same assembly frame, components, covers and green plates (v4) as light_power_box.py. Print frame = assembly frame: plate x = x,
up = y (from the pot face, Y0), plate z = z, so no rotation at all. Shaped for that direction:
  - floor 5 thick (z 2..7), side walls and floor in the rig core's gyroid between solid load paths, thickening into every band
    above it; pot face (on the plate), battery-side wall and the cable-exit area solid;
  - the wire bay's slot wall leans 45 deg (starts nearer the rocker at the floor, same place at the top); 45 deg undersides on
    posts, rails, bosses and the battery relief; openings peak toward +y;
  - left for supports (light_power_box_stand, trees.py): the fuse-end wall, the wire bay's end wall, the bracket posts.
"""
import math
import numpy as np
from designs import light_power_box as P
from designs.light_power_box import (W, X0, X1, Y0, YP, YB, YI, Y1, ZF, ZW, ZB, ZD, STEP, ZS0, K, M3, M4, COMP, DX, DY, DR_W, DR_L, CX,
                                     CY, CAR_X0, CAR_X1, CAR_Y0, CAR_T, LIP, LOSS, FUX, FUY, POT_X, POT_Z, POT_NUB_R, EXIT_Y, EXIT_Z, EXIT_D,
                                     FR_BOSS, FR_Y0, FR_Y1, FR_T, WEDGE, COV_HOLES, BAY_HOLES, AD_HOLES, AD_SLOT, RED_X, BLK_X, WIRE_Z, CB)

EXPOSURE_S, BOTTOM_EXPOSURE_S = P.EXPOSURE_S, P.BOTTOM_EXPOSURE_S
XL, Z0, XB = -W, 2.0, P.BAY_X                             # left edge; underside of the floor; left edge of the wire bay
NW, NT = 5.3 + 0.6, 2.2 + 0.6                   # nut pocket, both in the layer plane here: +0.3 fitted perfectly in fan_clip (same direction, blue 2.3 s); smoky 2.8 s
NLO, NHI = 2.65 + 0.2, 2.65 + 0.8            # along the build, from the hole's centre: the lower edge is true, the upper one is a bridge that may
                                             # sag, so it gets 0.6 more (user)
GAP_D = 0.6                                  # round the driver and bracket (was 0.4)
HY = 0.2                                     # horizontal holes: that much taller along the build
RAMP = 6.0
GZ, GXR = 1.5, 3.3                          # gyroid phase in the floor slab / outer wall: no print islands (scanned)
LINES = [(18.0, 3.0), (41.0, 4.5), (72.0, 3.0), (105.0, 5.5), (129.5, 3.5)]        # solid cross strips of the floor (y, half)
RCOLS = [(FR_BOSS[0][1], 5.5), (65.0, 3.0)]                                        # and of the outer wall


def clip(a, lo, hi):
    return np.minimum(np.maximum(a, lo), hi)


def R(x, z, x0, x1, z0, z1):
    return (x >= x0) & (x <= x1) & (z >= z0) & (z <= z1)


def rel(y):
    """Battery relief: 8 past the adapter's pot end, back to 0 over 45 deg."""
    return min(max(8.0 - max(y - 0.2, 0.0), 0.0), 8.0)


def wall_out(y, z):
    return np.minimum(clip(X0 + z - ZS0, X0, STEP) + rel(y), STEP)


def wall_in(y, z):
    return np.minimum(clip(X0 + z - ZS0 + K, X0 + W, STEP + W) + rel(y), STEP + W)


def left(y):
    """Left edge of the floor: flares out 45 deg to the wire bay beside the adapter's rocker end."""
    return XL - min(max(y - (YB - (ZB - ZF) - (XL - XB)), 0.0), XL - XB)


def ramp(y, starts):
    """0 .. 1 over RAMP below each solid band's lower edge."""
    return max([0.0] + [1 - (b - y) / RAMP for b in starts if 0 <= b - y < RAMP])


def gyr(x, y, z, t=0.0):
    """The rig core's sheet gyroid (12 mm, 0.35), array-safe in z; t 0..1 thickens it to solid."""
    k = 2 * math.pi / P.GYR_P
    sy, cy = math.sin(k * (y + P.GYR_DY)), math.cos(k * (y + P.GYR_DY))
    a = k * (x + P.GYR_DX); z = z + GZ
    return abs(np.sin(a) * cy + sy * np.cos(k * z) + np.sin(k * z) * np.cos(a)) <= P.GYR_T + t * (1.6 - P.GYR_T)


def in_bands(y, bands):
    return any(abs(y - c) <= h for c, h in bands)


def bay_out(z):
    return YB - (ZB - clip(z, ZF, ZB))       # outer face of the leaning slot wall


HEX, WEB = 13.0, 2.2                         # end walls: honeycomb pitch and web (they print as ceilings on tree supports)


def honey(x, z):
    """True on the webs of a hexagonal grid in the x-z plane (distance to the nearest cell border <= WEB / 2)."""
    a, b = HEX, HEX * 3 ** 0.5
    def d(u, w):
        u, w = u - a * np.round(u / a), w - b * np.round(w / b)
        return u, w
    u1, w1 = d(x, z)
    u2, w2 = d(x - a / 2, z - b / 2)
    first = u1 ** 2 + w1 ** 2 <= u2 ** 2 + w2 ** 2
    u, w = abs(np.where(first, u1, u2)), abs(np.where(first, w1, w2))
    return a / 2 - np.maximum(u, u / 2 + w * 3 ** 0.5 / 2) <= WEB / 2


END_FILL, GYE = 'gyroid', 1.0                # end walls: gyroid like the rest (user; any phase prints on the trees: one piece, no islands), or 'honey'


def endfill(x, y, z):
    return honey(x, z) if END_FILL == 'honey' else gyr(x, y + GYE, z)


def block(x, y, z):
    """Walls and floor as if solid: support branches must not thread through the gyroid or the openings."""
    m = R(x, z, left(y), X1, Z0, ZF) | R(x, z, X1 - W, X1, Z0, ZW) | ((x >= wall_out(y, z)) & (x <= wall_in(y, z)) & (z >= Z0) & (z <= ZW))
    m = m | ((x >= XB) & (x <= X0) & (z >= ZF) & (z <= ZB) & (y >= bay_out(z)) & ((y <= bay_out(z) + W * 2 ** 0.5) | (x <= XB + W)))
    return m & (y <= Y1)


def hole(u, y, c, cy, d, extra=HY):
    return ((u - c) / d) ** 2 + ((y - cy) / (d + extra)) ** 2 <= 0.25


def mono(x, y, z):
    no = (x < -1e9) & (z < 0)
    if y < Y0 or y > Y1:
        return no
    # ── floor ──
    fl = R(x, z, left(y), X1, Z0, ZF)
    keep = (x < left(y) + 6) | (x > X1 - 7) | (abs(x - X0 - 1) <= 8) | (abs(x - AD_HOLES[0][0]) <= 3) | (abs(x - AD_HOLES[1][0]) <= 3)
    keep = keep | ((abs(x - 100) <= 2) & (z >= Z0))
    for c in AD_HOLES:
        keep = keep | ((x - c[0]) ** 2 + (y - c[1]) ** 2 <= 81.0)
    solid = y < Y0 + 8 or y > Y1 - 6 or in_bands(y, LINES)
    s = fl if solid else fl & (keep | gyr(x, y, z, ramp(y, [c - h for c, h in LINES] + [Y1 - 6])))
    # ── battery-side wall (solid) and outer wall ──
    xo, xi = wall_out(y, z), wall_in(y, z)
    up = (z > Z0) & (z <= ZW)
    s = s | ((x >= xo) & (x <= xi) & up)
    if FR_Y0 - 1 <= y <= FR_Y1 + 1:
        s = s | ((x >= xi - 0.01) & (x <= xi + WEDGE) & (z >= ZD - 1.5) & (z <= ZD + FR_T + 1))
    ow = R(x, z, X1 - W, X1, Z0, ZW)
    if y < 1 or y > FR_BOSS[1][1] - 5.5 or in_bands(y, RCOLS):
        s = s | ow
    else:
        s = s | (ow & ((z <= ZF + 3) | (z >= ZW - 5) | gyr(x + GXR, y, z, ramp(y, [c - h for c, h in RCOLS] + [FR_BOSS[1][1] - 5.5]))))
    f = 3.0 - (9.0 - clip(ZF + 3 - z, 0, 3) ** 2) ** 0.5                                 # 3 mm fillets, floor to walls
    s = s | ((z > ZF - 0.01) & (z < ZF + 3) & (((x > xi - 0.01) & (x < xi + f) & (y < 118)) | ((x < X1 - W + 0.01) & (x > X1 - W - f) & (y < 100))))
    # ── end walls ──
    if y <= YP:
        s = s | ((x >= xo) & (x <= X1) & up)
    if y >= YI:
        rim = (x <= xi + 3.5) | (x >= X1 - W - 3.5) | (z <= ZF + 4) | (z >= ZW - 5)
        s = s | ((x >= xo) & (x <= X1) & up & (rim | endfill(x, y, z)))
    # ── wire bay ──
    bay = (x >= XB) & (x <= X0 + 0.01) & (z >= ZF - 0.01) & (z <= ZB)
    bo = bay_out(z)
    slot = (y >= bo) & (y <= bo + W * 2 ** 0.5)
    for wx in (RED_X, BLK_X):
        slot = slot & ~((abs(x - wx) <= 2.7) & (z >= ZF + WIRE_Z - 2.7))
    s = s | (bay & slot)
    s = s | (bay & (y >= bo) & (x <= XB + W) & ((z >= ZB - 4) | (z <= ZF + 3) | (y > YI - 9) | gyr(x, y, z, ramp(y, [YI - 9]))))
    if y >= YI:
        s = s | (bay & ((x <= XB + 5.5) | (x >= X0 - 4) | (z <= ZF + 3) | (z >= ZB - 4) | endfill(x, y, z)))
    # ── things standing on the floor / walls, all with 45 deg undersides toward the plate ──
    for c in FR_BOSS:                                                                  # clamp frame posts, grown out of the outer wall
        lo = c[1] - 4.5
        if lo - 9.7 <= y <= c[1] + 4.5:
            r = (X1 - W) - (c[0] - 4.6)
            s = s | R(x, z, X1 - W - min(r, r - (lo - y)) if y < lo else c[0] - 4.6, X1 - W + 0.01, ZF - 0.01, ZD - 0.3)
        if c is FR_BOSS[1] and y > CAR_Y0 + CAR_T + LIP + 0.1:                         # room for the buck's lower wires
            s = s & ~((x > CAR_X1 + 1.3) & (x < X1 - W) & (z > ZF) & (z < ZF + 8.5) & (y < c[1] + 4.6))
        s = s & ~(hole(x, y, *c, M3) & (z > ZD - 9) & (z < ZD))
        if -NLO <= y - c[1] <= NHI:
            s = s & ~R(x, z, c[0] - 9, c[0] + NW / 2, ZD - 1.6 - NT, ZD - 1.6)
    if DY - 12.7 <= y <= DY - GAP_D:                                                     # driver rail, pot end
        s = s | R(x, z, CX - 15, CX + 15, ZF - 0.01, ZF + min(10.0, y - (DY - 12.7)))
    if DY + DR_L + GAP_D <= y <= DY + DR_L + 2.7:                                        # driver stop, other end: a wedge, touches at the floor
        s = s | R(x, z, CX - 15, CX + 15, ZF - 0.01, ZF + 1.5 + (y - DY - DR_L - GAP_D))
    if abs(y - CY) <= 28:
        s = s | R(x, z, DX - 2.4, DX - 0.4, ZF - 0.01, ZF + min(4.0, y - CY + 28)) | R(x, z, DX + DR_W + 0.8, DX + DR_W + 2.4, ZF - 0.01, ZF + 1)
    g0, g1 = CAR_Y0 + LOSS - 0.4, CAR_Y0 + CAR_T + 0.5
    if CAR_Y0 - 1.9 <= y <= CAR_Y0 + CAR_T + LIP:                                      # bracket posts
        s = s | R(x, z, CAR_X0 - 2.7, CAR_X0 + 2.5, ZF - 0.01, ZF + 14) | R(x, z, CAR_X1 - 2.5, CAR_X1 + 1.6, ZF - 0.01, ZF + 14)
        if g0 <= y <= g1:
            s = s & ~R(x, z, CAR_X0 - GAP_D, CAR_X1 + GAP_D, ZF, ZF + 30)
    if FUY - 5.8 <= y <= FUY - 0.8:                                                    # fuse stop, in the wire bay
        s = s | R(x, z, FUX + 13, FUX + 25, ZF - 0.01, ZF + (y - (FUY - 5.8)))
    # ── cover bosses ──
    for (bx, by, sx, sy), c in zip(P.COV_BOSS, COV_HOLES):
        d = (y - by) * sy
        r = CB if -0.01 <= d <= CB else CB - (d - CB) if sy < 0 and CB < d < 2 * CB else 0
        if r > 0:
            s = s | (R(x, z, min(bx, bx + sx * r), max(bx, bx + sx * r), ZW - 11, ZW))
        s = s & ~(hole(x, y, *c, M3) & (z > ZW - 10) & (z <= ZW))
        if (c[1] - NLO <= y <= c[1] + 20) if sy > 0 else (c[1] - 20 <= y <= c[1] + NHI):
            s = s & ~R(x, z, c[0] - NW / 2, c[0] + NW / 2, ZW - 2.2 - NT, ZW - 2.2)
    a, b = BAY_HOLES
    d = YI - y
    r = CB if -0.01 <= d <= CB else CB - (d - CB) if CB < d < 2 * CB else 0
    if r > 0:
        s = s | R(x, z, XB + W - 0.01, XB + W + r, ZF - 0.01, ZB)
    s = s | (R(x, z, b[0] - CB / 2, X0 + 0.01, ZB - 10, ZB) & (y >= bo) & (y <= b[1] + CB / 2))
    for c in (a, b):
        s = s & ~(hole(x, y, *c, M3) & (z > ZB - 9) & (z <= ZB))
        if -NLO <= y - c[1] <= NHI:
            s = s & ~(R(x, z, c[0] - NW / 2, c[0] + 20, ZB - 2 - NT, ZB - 2) if c is a else R(x, z, c[0] - 20, c[0] + NW / 2, ZB - 2 - NT, ZB - 2))
    # ── openings ──
    h = 8.4 - max(0.0, y - 138.4)                                                      # wires, bay to box: peak toward +y; the black one passes under the lid's screw post
    if y >= 121 and h > 0:
        s = s & ~((x > X0 - 1) & (x < X0 + W + 3.5) & (abs(z - (ZF + 8.4)) <= h))
    r = EXIT_D / 2
    d = y - EXIT_Y
    h = (max(r * r - d * d, 0.0)) ** 0.5
    if r * 0.7071 < d < r * 1.4142:
        h = max(h, r * 1.4142 - d)
    right = x > X1 - W - 0.01
    if h > 0:
        s = s & ~(right & (abs(z - EXIT_Z) <= h))
    if abs(abs(d) - 8) <= 1.3:
        s = s & ~(right & (abs(z - EXIT_Z) <= 2.8))
    if y <= YP + 0.01:
        s = s & ~((x - POT_X) ** 2 + (z - POT_Z) ** 2 <= ((8.64 + 0.3 + COMP) / 2) ** 2)
        if y > YP - 1.9:
            s = s & ~R(x, z, POT_X + POT_NUB_R - 2.3, POT_X + POT_NUB_R + 2.3, POT_Z - 1.6, POT_Z + 1.6)
    for c in AD_HOLES:
        s = s & ~((((x - c[0]) ** 2 + max(abs(y - c[1]) - AD_SLOT, 0.0) ** 2) <= (M4 / 2) ** 2) & (z <= ZF + 0.01))
    return s


BOUNDS = (XB, X1, Y0, Y1, Z0, ZW)
