"""Clear lids of the one-piece power box, flat, Siraya Ultra-Clear: shapes shared by light_power_box_lid_bay / _lid_main.

Assembly frame of light_power_box.py. Printed inner face on the plate; the outer face carries the diffusing bumps. Flat sheets, no
notches: the screws place them. Window over the voltage display (user's measurements 2026-12-27) with PAD_W all round, so all of it
shows to ~40 deg off straight (display ~11 below the lid). Brush a thin coat of resin on both window faces: a smooth face as
printed blurs from ~8 mm (texture coupon F).
"""
import numpy as np
from designs import light_power_box as P
from geometry import implicit_piece

EXPOSURE_S, BOTTOM_EXPOSURE_S = 2.5, 15.0
T, EF_H, EF_IN = P.COVER_T, 0.5, 0.3
FINE, COARSE = (0.2, 0.5), (0.4, 0.8)            # bump height, hex pitch. FINE = coupon E (printed standing); flat it is only 4 layers
MAIN_TEX = COARSE                                # the bay lid decides
SCREW_R, RIM = 4.2, 1.2                          # plain round the screw heads / along the edges

DISP = (92.3, 106.3, 40.7, 63.2)
PAD_W, WIN_R = 10.0, 4.0
WIN = (DISP[0] - PAD_W, DISP[1] + PAD_W, DISP[2] - PAD_W, DISP[3] + PAD_W)
PATCH = (2.0, 16.0, 119.0, 127.0)                # smooth spot on the bay lid, to try the clear coat on
SPLIT = 28.0                                     # bay lid: FINE left of this x, COARSE right

MAIN = (P.STEP, P.X1, P.Y0, P.Y1)
BAY = (P.BAY_X, P.X0 - 0.7, P.YB, P.Y1)
TAB = (P.X1 - 0.5, P.X1 + 12.0, 60.0, 78.0, 0.8) # main lid's pry tab, thin: snap or cut it off


def bumps(x, y, h, p):
    ry = p * 3 ** 0.5
    d2 = None
    for o in (0.0, 0.5):
        a, b = (x / p - o - np.round(x / p - o)) * p, (y / ry - o - np.round(y / ry - o)) * ry
        q = a * a + b * b
        d2 = q if d2 is None else np.minimum(d2, q)
    return h * np.sqrt(np.maximum(1 - d2 / (p / 2) ** 2, 0.0))


def rrect(x, y, b, r):
    dx, dy = np.maximum(abs(x - (b[0] + b[1]) / 2) - (b[1] - b[0]) / 2 + r, 0.0), np.maximum(abs(y - (b[2] + b[3]) / 2) - (b[3] - b[2]) / 2 + r, 0.0)
    return dx * dx + dy * dy <= r * r


def outline(x, y, main, e=0.0):
    b, holes = (MAIN, P.COV_HOLES) if main else (BAY, P.BAY_HOLES)
    s = P.rect(x, y, b[0] + e, b[1] - e, b[2] + e, b[3] - e)
    for c in holes:
        s = s & ~P.circ(x, y, c, P.M3 + 2 * e)
    if not main:
        s = s & ~P.rect(x, y, P.FUX + 6 - e, P.FUX + 44 + e, P.FUY - 1.2 - e, P.YI + e)
    return s


def lid(x, y, h, main):
    """h: mm above the plate (inner face)."""
    if h <= T:
        s = outline(x, y, main, EF_IN * max(1 - h / EF_H, 0.0))
        return s | P.rect(x, y, TAB[0], TAB[1], TAB[2], TAB[3]) if main and h <= TAB[4] else s
    tex = outline(x, y, main, RIM)
    for c in (P.COV_HOLES if main else P.BAY_HOLES):
        tex = tex & ~P.circ(x, y, c, 2 * SCREW_R)
    if main:
        return tex & ~rrect(x, y, WIN, WIN_R) & (bumps(x, y, *MAIN_TEX) >= h - T)
    tex = tex & ~rrect(x, y, PATCH, 2.0)
    return tex & (((x < SPLIT - 0.5) & (bumps(x, y, *FINE) >= h - T)) | ((x > SPLIT + 0.5) & (bumps(x, y, *COARSE) >= h - T)))


def piece(main):
    """Plate (x, up, z) = assembly (y, z, x): a proper rotation, no mirror."""
    x0, x1, y0, y1 = MAIN if main else BAY
    if main:
        x1 = TAB[1]
    return implicit_piece(y1 - y0, T + COARSE[0], x1 - x0, lambda px, h, pz: lid(pz + x0, px + y0, h, main), x0=-(y1 - y0) / 2, z0=-(x1 - x0) / 2)
