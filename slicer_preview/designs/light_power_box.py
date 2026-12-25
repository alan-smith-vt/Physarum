"""Light power box v1 (2026-12-24): DeWalt adapter + cutoff + buck + driver + dimmer pot for the omni light.

Option A of sketches/light_power_box_split_sketch.py: every part prints flat. Parts, in one assembly frame (mm):
x right (adapter -> electronics), y up the box (pot / battery-release end -> fuse end), z out of the wearer's back
(z = 0: the tray's underside). Adapter footprint x 0..60.96, y 0..87.

  tray      adapter seat, finger slot for the adapter's rocker, wire bay for the 12 AWG
  box       driver, cutoff, buck, fuse, pot; its floor flange lies on the tray, one adapter M4 clamps both
  frame     clamps the driver (left edge wedges under the box's 45 deg wall, 2 x M3 at the right), carries the cutoff
  carrier   buck bracket: screw the buck on at the bench, drop it into the two grooved posts; its ear shares the frame's upper screw
  cover     flat clear plate over the box        bay_cover   flat plate over the wire bay

CURRENT BODY: light_power_box_mono.py (one piece, printed standing). This file still owns the dimensions, green plates and covers.
The flat tray / box below are history: last consistent at commit e98daff (box printed 2026-12-24: nut pockets too tight, fuse could
not reach); since then the fuse sits in the wire bay and the box is 1 mm wider.

Print plates: light_power_box_small (frame + carrier), light_power_box_plate_box / _tray / _covers.
Sources: user measurements 2026-12-24; Mean Well LDH-65 drawing (wires); photos (+-2: battery, rocker, buck, pot nub).
Hardware: M3 square nuts (5.3) in captive pockets, M3x6 (joint 4, cutoff 4,
buck 2), M3x10 (frame 2, one through the buck bracket's ear;
cover 4, bay cover 2); 18 nuts, 5.3 x 2.2.
"""
import math
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = 2.8, 20.0    # smoky black + Tenacious 75/25 (exposure_test_smoke)
COMP = 0.35                                  # resin holes print ~0.35 under
M3, M4 = 3.4 + COMP, 4.5 + COMP
NUT_F = 6.2                                  # pockets open on the plate face. Measured (user, green plates v1, smoky 2.8 s):
                                             # 5.6 x 5.6 printed 5.0 x 5.2, 5.6 x 7.6 printed 5.3 x 7.0;
                                             # v4: 6.2 x 6.2 printed 5.8 x 5.8 (frame), 5.8 x 6.0 (bracket). Plate-face pockets only
ROOF, PAD = 1.6, 4.0                         # resin between board and nut (2.6 left an M3x6 short, user); pad half width
NUT, NUT_T = 5.3 + 0.4, 2.2 + 0.6            # side pockets, later layers: less padding (user; fan clip +0.3, gnss_shell +0.4). Nut 5.3 x 2.2 (measured); thickness along the build direction needs +0.6 (gnss_shell)

# ── components ──
AD_W, AD_L, AD_H = 60.96, 87.0, 30.0
AD_HOLES = [(AD_W / 2 - 11.11, 41.0), (AD_W / 2 + 11.11, 41.0)]
AD_SLOT = 1.5                                # +- along y
PACK_X, PACK_Z = AD_W / 2 + 43.18, 35.0      # battery's right edge; underside above the adapter's base (photo)
DR_W, DR_L, DR_H = 53.34, 76.2, 22.5
CO_W, CO_L, CO_H = 42.0, 57.0, 17.0
BK_L, BK_W, BK_H = 45.0, 21.0, 13.0
FU_L, FU_T, FU_H = 50.0, 16.0, 40.0
POT_D, POT_T, POT_NUB_R = 25.0, 13.4, 10.5
RED_X, BLK_X, WIRE_Z = 11.0, 45.6, 6.0       # 12 AWG exits at the adapter's rocker end (WIRE_Z above its base)

# ── shell ──
W, FL = 2.5, 4.0                             # FL: tray floor under the flange (4: a 2.4 deep nut pocket + 1.6 web)
X0, X1 = AD_W + 0.5, 140.5                   # box outside, below the slope (X1 was 139.5: the printed clamp frame was too tight, user)
X1_V4 = 139.5                                # what the printed green plates (v4) were made for: their shape must not move
TAB = 10.0                                   # both parts run this far past the adapter's pot end (lower joint screws)
YP = -TAB                                    # inside of the box's pot wall; tray and box ends are flush (user)
Y0, YB = YP - W, AD_L + 30.0                 # pot-end edge of both parts; wire-bay wall (30 finger slot)
YI = YB + W + 28.35                          # inside of the top wall
Y1 = YI + W
FLX = 26.0
ZF = FL + 3.0                                # component floor: tray 4 + flange / box floor 3 (adapter and box alike)
ZW = ZF + 48.5                               # box wall top
COVER_T = 2.5
STEP = PACK_X + 3.0                          # full-height wall, 3 clear of the battery
ZS1 = ZF + 34.0                                   # slope top (outside)
ZS0 = ZS1 - (STEP - X0)
K = W * 2 ** .5
RELIEF, YR = 8.0, 4.0                        # past the adapter's pot end the battery's latch end flares out sideways (photo,
                                             # ~2-6): the box's battery-side wall steps in 8 below y = YR
JOINTS = [(33.0, -5.2), (55.0, -5.2), (33.0, 102.0), (55.0, 102.0)]
# Rib joint (user, 2026-12-24: a flat 3 mm flange would snap along the box's edge). The box's floor is solid down to
# the tray's underside (flush); its flange is a 3 mm skin on FL-deep ribs that grow out of that floor, across the edge.
# The tray's fingers fill the grooves between them. (centre y, half width at z = 0, half width at z = FL)
GROOVES = [(c, 4.5, 1.5) for c in (10.0, 25.0, 51.0, 65.0, 79.0)]
LANDS = [(-5.2, 5.0, 4.0), (102.0, 5.0, 4.0)]            # wide fingers for the joint screws' nuts; all grooves stop at the box
RIB_CLR = 0.6                                # printed parts grow up to ~0.3 per face (pockets 0.6 under): both sides do

DX, DY = AD_W + 12.7, 24.4                   # driver corner (user: 1/2" from the adapter)
CX, CY = DX + DR_W / 2, DY + DR_L / 2
ZD = ZF + DR_H                               # driver top = frame underside
DR_WIRES = [(DX + a, DY + b) for a, b in ((45.86, 7.6), (21.56, 7.6), (14.11, 7.6), (8.11, 7.6),
                                          (12.66, DR_L - 6.0), (6.76, DR_L - 6.0))]     # red blk wht blu | out + -
LIP = 1.5                                    # groove lip above the bracket's face: solder under the buck leaves 2.0 (user; was 2.4)
LOSS = 0.45                                  # green plates v4 measure 2.5-2.6 for 3.0 (user): 0.3 trimmed + ~0.15 of their own
WEDGE = 0.0                                  # pad on the slope that takes up the frame's lower seat (gap 0.7 -> 0.3)
FR_T, FR_SO = 3.0, 3.0                       # frame plate, cutoff standoff
CC, CCY = CX + 3.0, CY + 0.8                 # cutoff centre
CO_HOLES = [(CC + a * 17.5, CCY + b * 25.0) for a in (-1, 1) for b in (-1, 1)]
FR_BOSS = [(132.0, DY - 6.0), (132.0, DY + DR_L + 7.0)]

CAR_X0, CAR_X1, CAR_Y0, CAR_T = 78.0, 126.0, DY + DR_L + 3.0, 3.0
CAR_Z1 = ZD + 3.0 + 3.0                      # its ear lies on the frame (3) and is 3 thick
EAR_X1, EAR_Y1 = X1_V4 - W - 0.4, FR_BOSS[1][1] + 4.5     # ear over the upper frame post: one M3x10 through both
BKX, BKZ = (CAR_X0 + CAR_X1) / 2, ZF + 2.5 + BK_W / 2
BK_HOLES = [(BKX + 15.0, BKZ + 8.25), (BKX - 15.0, BKZ - 8.25)]      # confirmed on green plate v1
BK_RESTS = [(BKX - 15.0, BKZ + 8.25), (BKX + 15.0, BKZ - 8.25)]      # no holes there: plain supports (user)
BLOB_X, BLOB_H = 17.2, 1.3                   # solder blobs under the corner pads, from here out: keep 1.3 clear of them
FUX, FUY = 12.0, YI - 1.0 - FU_T             # in the wire bay (user: only 85 of 12 AWG before the fuse, and it is not removable):
                                             # body FUX+8 .. +42 on edge against the end wall, dropped in from above, cap out through the lid
BAY_X = -12.5                                # the bay runs out to the battery's left edge: room for the red wire's bend
POT_X, POT_Z = CX + 15.0, ZF + 19.5
EXIT_Y, EXIT_Z, EXIT_D = 125.0, ZF + 34.0, 9.0 + COMP
COV_BOSS = [(STEP + W, YP, 1, 1), (X1 - W, YP, -1, 1), (STEP + W, YI, 1, -1), (X1 - W, YI, -1, -1)]
CB = 9.0
COV_HOLES = [(x + sx * CB / 2, y + sy * CB / 2) for x, y, sx, sy in COV_BOSS]
ZB = ZF + 19.5                                    # wire-bay wall top
BAY_BOSS = [(BAY_X + W, YI, 1, -1), (X0 - 0.7, YB + W, -1, 1)]
BAY_HOLES = [(x + sx * CB / 2, y + sy * CB / 2) for x, y, sx, sy in BAY_BOSS]


def rect(x, y, x0, x1, y0, y1):
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def circ(x, y, c, d):
    return (x - c[0]) ** 2 + (y - c[1]) ** 2 <= (d / 2) ** 2


def slope_out(z):
    return min(max(X0, X0 + z - ZS0), STEP)


def slope_in(z):
    return min(max(X0 + W, X0 + z - ZS0 + K), STEP + W)


def relief_out(z):
    return min(slope_out(z) + RELIEF, STEP)


def relief_in(z):
    return min(slope_in(z) + RELIEF, STEP + W)


def grooves(y, z, which, grow=0.0):
    m = y < -1e9
    for c, b, t in which:
        m = m | (abs(y - c) <= b + (t - b) * z / FL + grow)
    return m


# The five middle fingers are FULL depth (straight sides, up through slots in the skin) to XS, then a 45 deg ramp down to a
# short tapered tip under the skin (user, 2026-12-24: 4 mm deep fingers would snap at their root; a step far from the tip
# would only move the weak spot). See sketches/light_power_box_scarf_sketch.py and light_power_box_strength.py.
XS, SKIN_CLR, FILLET = 54.0, 0.3, 1.5


def slots(x, y, z):
    """What the box leaves open for the tray's fingers (z <= ZF, x < X0)."""
    full = (z <= FL + (XS - x)) & (x < XS)
    grow = np.maximum(FILLET - (x - FLX), 0.0) + min(max(z - 4.8, 0.0), 1.8)      # rib tops chamfered: area falls gradually
    m = y < -1e9
    for c, b, _ in GROOVES:
        m = m | (full & (abs(y - c) <= b + grow))
    return m | (grooves(y, z, GROOVES + LANDS) if z <= FL else m)


def fingers(x, y, z):
    full = (z <= FL + (XS - x) - 0.7) & (x < XS)
    grow = np.maximum(FILLET - (x - FLX + 0.7), 0.0)
    m = y < -1e9
    for c, b, _ in GROOVES:
        m = m | (full & (abs(y - c) <= b - RIB_CLR + grow))
    return m | (grooves(y, z, GROOVES + LANDS, -RIB_CLR) if z <= FL - SKIN_CLR else m)


def sq(x, y, c, s=NUT):
    return rect(x, y, c[0] - s / 2, c[0] + s / 2, c[1] - s / 2, c[1] + s / 2)


# ── solid load paths; everything else in the floors and walls is the rig core's sheet gyroid (12 mm, 0.35), open through ──
GYR_P, GYR_T, RAMP = 12.0, 0.35, 6.0
GYR_LO, GYR_HI = 3.0, 6.4                    # see fill_box; the driver sits on the strips and rails
DISHES = [(26.0, 51.0, 83.5, 97.0), (26.0, 51.0, 107.0, 116.3), (26.0, 34.5, 29.5, 46.5)]    # wide blocks under the adapter / slot: x0, x1, y0, y1
M4_Y, POST0, POST1 = AD_HOLES[1][1], FR_BOSS[0][1], FR_BOSS[1][1]
# across the box, from the joint's ribs to the far wall: (centre, half width)
CROSS = [(18.0, 2.0), (M4_Y, 2.4), (72.0, 2.0), (105.5, 2.2)]    # frame post + driver rail | adapter M4
#                                       | mid rib | driver rail, bracket, frame post, upper joint | fuse rib


HAUNCH = 2.8                                 # extra half width of the cross strips over the first 18 mm inside the box edge


def bands(v, lines):
    m = v < -1e9
    for c, h in lines:
        m = m | (abs(v - c) <= h)
    return m


GYR_DX, GYR_DY = 1.7, 0.5                    # phase: every wall's 2.5 mm slab cuts the sheet without print islands (scanned)


# Floor v5 (2026-12-24): peak layer area under ~8,000 mm2 and no cliff where the floor ends (the first box: 12,500 -> 1,700).
# Everything narrows upward by 45 deg or less, so nothing overhangs. Offsets in mm above the plate.
TAPER_Z, TAPER, FILLET_W = 0.5, 4.0, 5.0     # strips start narrowing here; by this much per side at the floor's top; wall fillet


def taper(z):
    return TAPER * min(max((z - TAPER_Z) / (5.0 - TAPER_Z), 0.0), 1.0)      # done by z = 5, above the skin's first layers


def pads(x, y):
    """Solid under everything that stands on the box floor."""
    m = rect(x, y, DX - 2.6, DX - 0.2, CY - 28.5, CY + 28.5) | rect(x, y, DX + DR_W + 0.2, DX + DR_W + 2.2, CY - 28.5, CY + 28.5)
    m = m | rect(x, y, CX - 16, CX + 16, DY - 2.8, DY - 0.1) | rect(x, y, CX - 16, CX + 16, DY + DR_L + 0.1, DY + DR_L + 2.8)
    m = m | rect(x, y, FUX + 8.5, FUX + 41.5, FUY - 2.6, FUY)
    m = m | rect(x, y, X0, X0 + RELIEF + W + 0.8, Y0, YR + W + 0.6)     # stepped-in wall
    for c in FR_BOSS:
        m = m | rect(x, y, c[0] - 5.4, X1, c[1] - 5.3, c[1] + 5.3)
    return m | rect(x, y, CAR_X0 - 3.5, CAR_X0 + 3.3, CAR_Y0 - 2.7, CAR_Y0 + 5.3) | rect(x, y, CAR_X1 - 3.3, CAR_X1 + 2, CAR_Y0 - 2.7, CAR_Y0 + 5.3)


def gyr(x, y, z, t=0.0):
    """t 0 .. 1: sheet thickness from GYR_T up to solid (the core's fill ramp), used under every solid band."""
    k = 2 * math.pi / GYR_P
    sz, cz = math.sin(k * z), math.cos(k * z)
    x, y = x + GYR_DX, y + GYR_DY
    return abs(np.sin(k * x) * np.cos(k * y) + np.sin(k * y) * cz + sz * np.cos(k * x)) <= GYR_T + min(max(t, -0.2), 1.0) * (1.6 - GYR_T)


def fill_box(x, y, z):
    f = keep_box(x, y, z)
    if z <= ZF:
        # the gyroid fades out by HEIGHT (user: earlier than everything else): GYR_LO above the plate in the middle of an opening,
        # GYR_HI beside the solid strips. Fading the sheets' thickness instead left thousands of sub-pixel crumbs.
        d = abs(y - (Y0 + 2))
        for c in [c for c, _ in CROSS] + [Y1 - 2]:
            d = np.minimum(d, abs(y - c))
        return f | (gyr(x, y, z, -0.12) & (z <= GYR_HI - (GYR_HI - GYR_LO) * np.minimum(d / 15.0, 1.0)))
    left = x < STEP + W + 0.1
    xl = x - slope_out(z) + STEP                                 # the pattern leans with the battery-side wall, so every layer
    rim = max((z - (ZW - 5 - RAMP)) / RAMP, 0.0)                           # cuts it like the upright part (else: crumbs on the slope)
    f = f | (left & gyr(xl, y, z, rim)) | (~left & gyr(x, y, z, rim))
    if z < ZD - 3:                                               # up into the clamp frame's wedge band
        f = f | (left & (y > FR_Y0 - 3) & (y < FR_Y1 + 3) & gyr(xl, y, z, max((z - (ZD - 3 - RAMP)) / RAMP, 0.0)))
    if z < EXIT_Z - 9:                                           # and into the cable exit's pad
        f = f | ((x > X1 - W - 0.1) & (abs(y - EXIT_Y) <= 13) & gyr(x, y, z, max((z - (EXIT_Z - 9 - RAMP)) / RAMP, 0.0)))
    return f


def keep_box(x, y, z):
    if z <= ZF:                                                  # floor: the snap line, rim, cross ribs, one spine
        g = taper(z)
        flare = HAUNCH * np.minimum(np.maximum((X0 + 32 - x) / 14.0, 0.0), 1.0)     # strips widen toward the joint: it bends here next
        return ((x < X0 + 4.4 - g * .4) | (x > X1 - 3.2 + g * .15) | (y < Y0 + 3.2 - g * .15) | (y > Y1 - 3.2 + g * .15) | pads(x, y)
                | bands(y, [(c, max(h - g * .25, 1.0) + flare) for c, h in CROSS]))
    if z <= ZF + 3 or z >= ZW - 5:                               # foot and rim of every wall
        return (x > -1e9) & (y > -1e9)
    left, right, pot, top = x < STEP + W + 0.1, x > X1 - W - 0.1, y < YP + 0.1, y > YI - 0.1
    m = (left | (x > X1 - 10)) & ((y < Y0 + 10) | (y > Y1 - 10))                                       # corner columns
    m = m | (left & (y < YR + 10))                                                                    # the relief step
    m = m | (left & bands(y, CROSS[1:4])) | (right & (bands(y, [(POST0, 5.5), (POST1, 5.5), (65.0, 3.0)])))
    if ZD - 3 <= z <= ZD + FR_T + 3:                             # the clamp frame wedges against the slope here
        m = m | (left & (y > FR_Y0 - 3) & (y < FR_Y1 + 3))
    if z <= ZF + 16:                                             # round the 12 AWG openings
        m = m | (left & (y > 126))
    m = m | (right & (y > POST1))                                # all round the light cable's exit, post to corner (user)
    return m | pot | left | (top & (abs(x - 106.0) <= 3))        # pot face and battery-side wall are solid (user)


def keep_tray(x, y, z):
    if z <= ZF:
        return ((x > FLX - 12) | (x < 3.5)) & (y < YB + W + 3) | (y < Y0 + 7) | bands(y, [(M4_Y, 9.0), (102.0, 6.0), (10.0, 3.0), (75.0, 3.0)]) \
            | (y > Y1 - 6) | (y > YB) & ((x < 3.5) | (x > X0 - 7) | (abs(x - 29) <= 3))
    return (z <= ZF + 3) | (z >= ZB - 4) | (x < 7) & (y > Y1 - 9) | (y < YB + W + 0.1) & (bands(x, [(RED_X, 6.0), (BLK_X, 6.0)]) | (x > 51)) \
        | (y > YI - 0.1) & ((x > X0 - 6) | (abs(x - 29) <= 3)) | (x < 0.1) & (y < YB + 6)


def tray(x, y, z):
    xr = X0 - 0.7
    fill = keep_tray(x, y, z) | gyr(x + 1.0, y, z, max((z - (ZB - 4 - RAMP)) / RAMP, 0.0) if z > ZF else 0.0)
    s = rect(x, y, -W, xr, Y0, Y1) & (0 <= z <= ZF) & fill
    seat = (x > FLX - 0.7) & (y < YB)
    if z <= ZF:
        s &= ~(seat & ~fingers(x, y, z))
    else:
        s &= ~seat
    if z > ZF:
        s = rect(x, y, -W, xr, YB, Y1) & (z <= ZB) & ~rect(x, y, 0, xr + 1, YB + W, YI) & fill
        for (bx, by, sx, sy), h in zip(BAY_BOSS, BAY_HOLES):
            if z <= ZB:
                s |= sq(x, y, h, CB)
                s &= ~(circ(x, y, h, M3) & (z > ZB - 9))
                if ZB - 2.0 - NUT_T <= z <= ZB - 2.0:            # nut slides in along x, from the bay
                    s &= ~(rect(x, y, h[0] - NUT / 2, h[0] + 20, h[1] - NUT / 2, h[1] + NUT / 2) if sx > 0 else
                           rect(x, y, h[0] - 20, h[0] + NUT / 2, h[1] - NUT / 2, h[1] + NUT / 2))
        if z >= ZF + WIRE_Z - 2.7:                               # the 12 AWG drop in from above
            for wx in (RED_X, BLK_X):
                s &= ~rect(x, y, wx - 2.7, wx + 2.7, YB - 1, YB + W + 0.01)
    for c in AD_HOLES:
        s &= ~(circ(x, y, (c[0], c[1] - AD_SLOT), M4) | circ(x, y, (c[0], c[1] + AD_SLOT), M4)
               | rect(x, y, c[0] - M4 / 2, c[0] + M4 / 2, c[1] - AD_SLOT, c[1] + AD_SLOT))
    for c in JOINTS:
        s &= ~circ(x, y, c, M3)
        if z <= 2.8:
            s &= ~sq(x, y, c, NUT_F)                                    # nut from below
    return s


def box(x, y, z):
    s = rect(x, y, FLX, X0 + 0.01, Y0, YB - 0.7) & (0 <= z <= ZF)
    if z < 0 or z > ZW:
        return s
    xi = slope_in(z)
    shell = rect(x, y, slope_out(z), X1, Y0, Y1)
    if z > ZF:
        shell &= ~(rect(x, y, xi, X1 - W, YR + W, YI) | rect(x, y, relief_in(z), X1 - W, YP, YI))
        shell &= ~((x < relief_out(z)) & (y < YR))
    s = s | (shell & fill_box(x, y, z))
    if z <= ZF:
        s &= ~((x < X0) & slots(x, y, z))
        if z > ZF - 2.2:                                         # dished tops, 45 deg, 1.8 rim left at the top
            q = 1.8 + ZF - z
            for a, b, c, d in DISHES:
                s &= ~rect(x, y, a + q, b - q, c + q, d - q)
    inside = rect(x, y, xi - 0.01, X1 - W + 0.01, YP - 0.01, YI + 0.01)
    if ZF < z < ZF + FILLET_W:                                   # wall foot fillet, not under the fuse or in the wire opening
        q = FILLET_W - (FILLET_W ** 2 - (ZF + FILLET_W - z) ** 2) ** .5
        s |= inside & (y < 129) & ((x < xi + q) | (x > X1 - W - q) | (y < YP + q))
    if z > ZF:
        # driver: left stop, a rail at each end (it drops in between them, then slides left; no play along y), and a
        # 1 mm bump at the right that it drops over
        if z <= ZF + 4:
            s |= rect(x, y, DX - 2.4, DX - 0.4, CY - 28, CY + 28)
        if z <= ZF + 10:
            s |= rect(x, y, CX - 15, CX + 15, DY - 2.5, DY - 0.4)
            s |= rect(x, y, CX - 15, CX + 15, DY + DR_L + 0.4, DY + DR_L + 2.5)
        if z <= ZF + 1:
            s |= rect(x, y, DX + DR_W + 0.4, DX + DR_W + 2.0, CY - 28, CY + 28)
        # frame screw bosses, nut in from the left
        if z <= ZD - 0.3:
            for c in FR_BOSS:
                s |= rect(x, y, c[0] - 4.6, X1 - W + 0.01, c[1] - 4.5, c[1] + 4.5)
                s &= ~(circ(x, y, c, M3) & (z > ZD - 9))
                if c is FR_BOSS[1]:                              # notch, 45 deg roof: the buck's lower wires leave here
                    s &= ~((x > CAR_X1 + 1.3) & (x < X1 - W) & (y > CAR_Y0 + CAR_T + LIP + 0.1 + max(0.0, z - ZF - 8)) & (y < c[1] + 4.6) & (z < ZF + 13))
                if ZD - 1.6 - NUT_T <= z <= ZD - 1.6:
                    s &= ~rect(x, y, c[0] - 9, c[0] + NUT / 2, c[1] - NUT / 2, c[1] + NUT / 2)
        # pad for the frame's bevelled edge
        if ZD - 1.5 <= z <= ZD + FR_T + 1:
            s |= rect(x, y, xi - 0.01, xi + WEDGE, FR_Y0 - 1, FR_Y1 + 1)
        # grooved posts for the buck carrier
        if z <= ZF + 14:
            for a, b in ((CAR_X0 - 2.7, CAR_X0 + 2.5), (CAR_X1 - 2.5, CAR_X1 + 1.6)):
                s |= rect(x, y, a, b, CAR_Y0 - 1.9, CAR_Y0 + CAR_T + LIP) & inside
            s &= ~rect(x, y, CAR_X0 - 0.4, CAR_X1 + 0.4, CAR_Y0 + LOSS - 0.4, CAR_Y0 + CAR_T + 0.3)
        # fuse holder rib (the top wall is its other side)
        if z <= ZF + 12:
            s |= rect(x, y, FUX + 9, FUX + 41, FUY - 2.3, FUY - 0.3)
        # cover bosses hang in the corners, 45 deg underneath
        r = CB if z >= ZW - 9 else CB - (ZW - 9 - z)
        if r > 0:
            for (bx, by, sx, sy), h in zip(COV_BOSS, COV_HOLES):
                s |= rect(x, y, min(bx, bx + sx * r), max(bx, bx + sx * r), min(by, by + sy * r), max(by, by + sy * r))
                s &= ~(circ(x, y, h, M3) & (z > ZW - 10))
                if ZW - 2.2 - NUT_T <= z <= ZW - 2.2:
                    s &= ~rect(x, y, h[0] - NUT / 2, h[0] + NUT / 2, min(h[1] - sy * NUT / 2, h[1] + sy * 9),
                               max(h[1] - sy * NUT / 2, h[1] + sy * 9))
        # 12 AWG from the wire bay: one opening (user), 45 deg peaked top, all below the slope
        hw = 8.4 if z <= ZF + 9 else 8.4 - (z - ZF - 9)
        if hw > 0:
            s &= ~rect(x, y, X0 - 1, X0 + W + 0.5, 138.5 - hw, 138.5 + hw)
        right = x > X1 - W - 0.01
        # light cable exit (teardrop) + two zip-tie slots
        dz = z - EXIT_Z
        r = EXIT_D / 2
        hw2 = r * r - dz * dz
        hw = hw2 ** .5 if hw2 > 0 else 0
        if r * .7071 < dz < r * 1.4142:
            hw = max(hw, r * 1.4142 - dz)
        if hw > 0:
            s &= ~(right & (y >= EXIT_Y - hw) & (y <= EXIT_Y + hw))
        if abs(dz) <= 2.8:
            s &= ~(right & ((abs(y - EXIT_Y - 8) <= 1.3) | (abs(y - EXIT_Y + 8) <= 1.3)))
        # pot: shaft hole and nub slot in the bottom wall
        dz = z - POT_Z
        r = (8.64 + 0.3 + COMP) / 2
        if abs(dz) < r:
            hw = (r * r - dz * dz) ** .5
            s &= ~((y < YP + 0.01) & (x >= POT_X - hw) & (x <= POT_X + hw))
        if abs(dz) <= 1.6:
            s &= ~((y < YP + 0.01) & (y > YP - 1.9) & (abs(x - POT_X - POT_NUB_R) <= 2.3))
    for c in AD_HOLES[1:]:
        s &= ~(circ(x, y, (c[0], c[1] - AD_SLOT), M4) | circ(x, y, (c[0], c[1] + AD_SLOT), M4)
               | rect(x, y, c[0] - M4 / 2, c[0] + M4 / 2, c[1] - AD_SLOT, c[1] + AD_SLOT))
    for c in JOINTS:
        s &= ~circ(x, y, c, M3)
        if z > ZF - 1.0:
            s &= ~circ(x, y, c, 6.0 + COMP)                      # head sunk 1: an M3x6 passes the nut, flush below
    return s


FR_Y0, FR_Y1 = CO_HOLES[0][1] - 4.2, CO_HOLES[1][1] + 4.2
FR_X1 = X1_V4 - W - 0.4
FR_X0 = slope_in(ZD) + 0.25


def frame_drawn(x, y, z):
    h = z - ZD
    if h < 0 or h > FR_T + FR_SO:
        return (x < -1e9) & (y < 0)
    if h <= FR_T:
        s = rect(x, y, slope_in(z) + 0.25, FR_X1, FR_Y0, FR_Y1)
        s &= ~rect(x, y, CC - 11, CC + 11, CCY - 17, CCY + 17)                     # air + less resin
        s |= rect(x, y, DX + DR_W + 0.3, FR_X1, FR_BOSS[0][1] - 4.5, FR_BOSS[1][1] + 4.5)
    else:
        s = (x < -1e9) & (y < 0)
        for c in CO_HOLES:
            s = s | sq(x, y, c, 2 * PAD)
    for c in CO_HOLES:
        s &= ~circ(x, y, c, M3)
        if h <= FR_T + FR_SO - ROOF:
            s &= ~sq(x, y, c, NUT_F)                                                      # nut from below
    for c in FR_BOSS:
        s &= ~circ(x, y, c, M3)
    return s


def frame(x, y, z):
    """As printed (v4): LOSS thinner at the plate face, so everything above sits that much lower."""
    return frame_drawn(x, y, z + LOSS if z >= ZD else z)


def carrier(x, y, z):
    """Upright plate; the buck's component side faces +y (the fuse), nuts in its back."""
    d = y - CAR_Y0                                               # array-safe in every axis (it prints on its back)
    s = rect(x, y, CAR_X0, CAR_X1, CAR_Y0, CAR_Y0 + CAR_T) & (z >= ZF + 0.2) & (z <= CAR_Z1)
    ear = rect(x, y, CAR_X1 - 6, EAR_X1, CAR_Y0, EAR_Y1) & (z > ZD + FR_T) & (z <= CAR_Z1)
    s = (s | ear) & ~(circ(x, y, FR_BOSS[1], M3) & (z > ZD + FR_T))
    s = s & ~(circ(x, y, FR_BOSS[1], 6.0 + COMP) & (z > CAR_Z1 - 1.0))             # head sunk 1: the M3x10 clears its nut
    top = CAR_T + 3
    blob = (abs(x - BKX) > BLOB_X) & (d > top - BLOB_H)
    for c in BK_HOLES:                                           # box pads round the nut pockets, like the frame's
        dx, dz = abs(x - c[0]), abs(z - c[1])
        s = s | ((dx <= PAD) & (dz <= PAD) & (d >= 0) & (d <= top) & ~blob)
        s = s & ~((dx <= NUT_F / 2) & (dz <= NUT_F / 2) & (d <= top - ROOF)) & ~((x - c[0]) ** 2 + (z - c[1]) ** 2 <= (M3 / 2) ** 2)
    for c in BK_RESTS:                                           # between the corner pad's blob and the trimmer's pins
        q = abs(x - BKX)
        s = s | ((q >= 13.2) & (q <= 16.7) & ((x > BKX) == (c[0] > BKX)) & (abs(z - c[1]) <= 2.25) & (d >= 0) & (d <= top))
    return s


def cover(x, y, z):
    s = rect(x, y, STEP, X1, Y0, Y1) & (z > ZW) & (z <= ZW + COVER_T)
    for c in COV_HOLES:
        s &= ~circ(x, y, c, M3)
    return s


def bay_cover(x, y, z):
    s = rect(x, y, BAY_X, X0 - 0.7, YB, Y1) & (z > ZB) & (z <= ZB + COVER_T)
    s &= ~rect(x, y, FUX + 6, FUX + 44, FUY - 1.2, YI)                             # the fuse holder's cap stands out: change fuses without tools
    for c in BAY_HOLES:
        s &= ~circ(x, y, c, M3)
    return s


PARTS = dict(tray=(tray, (-W, X0, Y0, Y1, 0, ZB)), box=(box, (FLX, X1, Y0, Y1, 0, ZW)),
             frame=(frame, (FR_X0, FR_X1, FR_BOSS[0][1] - 4.5, FR_BOSS[1][1] + 4.5, ZD, ZD + 6 - LOSS)),
             carrier=(carrier, (CAR_X0, EAR_X1, CAR_Y0, EAR_Y1, ZF + 0.2, CAR_Z1)),
             cover=(cover, (STEP, X1, Y0, Y1, ZW, ZW + COVER_T)),
             bay_cover=(bay_cover, (BAY_X, X0 - 0.7, YB, Y1, ZB, ZB + COVER_T)))


def flat_piece(name, x0, z0):
    """Assembly z up; plate (x, up, z) = assembly (y, z, x): a cyclic permutation, so a proper rotation (no mirror)."""
    fn, (ax0, ax1, ay0, ay1, az0, az1) = PARTS[name]
    return implicit_piece(ay1 - ay0, az1 - az0, ax1 - ax0,
                          lambda px, h, pz: fn(pz + ax0, px + ay0, h + az0), x0=x0, z0=z0)


def centred(name):
    _, (ax0, ax1, ay0, ay1, _, _) = PARTS[name]
    return flat_piece(name, -(ay1 - ay0) / 2, -(ax1 - ax0) / 2)


PIECES = [centred('box')]
