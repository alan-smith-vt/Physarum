"""Fan clip v2 (2026-12-20; v1 printed and fitted the same day): holds the 92 mm fan to the AXP90 head now that the fan's screw holes carry the LED posts.

Drawing: sketches/fan_clip_sketch.py (out/fan_clip_sketch.png). One clip per corner, 4 printed (2 + 2 mirrored).

Head frame (mm): copper contact face z = 0, LED up, fan below; one corner at +x +y, the strap drops on the face
where the fin block's edge is at 47.5 (no heat pipes there, user).
  - top leg: under the CPU-plate arm (z -0.7 .. 3.8), M3 x 6 down from the top through the 1.6 mm arm into a
    captive 5.3 mm square nut (pocket opens inward, toward the fins: slide the nut in before fitting)
  - strap: 8 x 3, outside the fin block (1.0 clear), from the arm down to the fan
  - tab: 8.0 thick into the 8.4 gap between the fan's 3 mm flanges, the LED post's M4 screw through it
Numbers: arm hole (+-28, +-44.25) (x from the photo scale vs the 78 mm studs; y ~3 outside the fan hole, user's
eyeball), fan holes +-41.25, flanges 3 / gap 8.4 (user), CPU plate 1.6 thick, 11.2 clear below it (user).

Print: lying on the strap's outer face (print up = head -y, toward the cooler). Both legs rise at ~47-49 deg,
no supports; the tab's 8.0 thickness lies in the plate plane (XY accuracy); both holes print horizontal.
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.3                 # clear blue + Tenacious, as light_optic_v1
BOTTOM_EXPOSURE_S = 20.0

RESIN_HOLE_COMP = 0.35           # holes print ~0.35 under (cage_v2 fit strip)

# ── head frame ──
ARM_TOP_Z, ARM_BOT_Z = 5.4, 3.8          # CPU-plate arm (1.6 thick, underside on the glass top)
P = (28.0, 41.25 + 3.0)                  # arm hole
T = (41.25, 41.25)                       # fan hole
FIN_EDGE = 47.5                          # fin block half-width on the strap face
FAN_Z1, FLANGE_T, GAP = -21.0, 3.0, 8.4
DROP_EXTRA = 1.0                         # v1 print came out ~1 mm short, arm to flange gap (user, 2026-12-20)
FAN_Z1 -= DROP_EXTRA
TAB_Z0 = FAN_Z1 - FLANGE_T - GAP + 0.2   # -32.2
TAB_Z1 = FAN_Z1 - FLANGE_T - 0.2         # -24.2 (8.0 thick)
LEG1_Z0 = ARM_BOT_Z - 4.5                # -0.7

STRAP_W, STRAP_T = 8.0, 3.0
Y_IN = FIN_EDGE + 1.0                    # strap inner face 48.5
Y_OUT = Y_IN + STRAP_T                   # 51.5 = on the build plate
D = (33.0, Y_IN + STRAP_T / 2)           # where the legs meet the strap
LEG_R = 5.0                              # legs are stadiums 10 wide (rounded ends)

M3_HOLE = 3.4 + RESIN_HOLE_COMP
M4_HOLE = 4.5 + RESIN_HOLE_COMP
# The fan has a rib between its flanges from each screw boss diagonally out to the frame corner; v1's tab end sat
# on it, pushing the clip outward so the M4 bit into the tab hole (user, 2026-12-20). v2: the tab stops short of the
# The rib runs from each screw boss diagonally INWARD, toward the fan centre (user, 2026-12-20, marked on
# out/fan_clip_corner.png), starting a little under 2.5 mm from the screw; v1's ~2.6 mm wall there needed forcing.
# v2 (user): no cutout for the rib; the tab's whole fan-centre side is thinned so the wall there is RIB_WALL. A full
# ring stays round the screw so a knock can't pop the clip off (an open U-notch was too easy to dislodge).
RIB_WALL = 1.6
NUT = 5.3 + 0.3                          # square nut + clearance
NUT_Z0, NUT_Z1 = ARM_BOT_Z - 1.0 - 2.6, ARM_BOT_Z - 1.0   # 0.2 .. 2.8; M3 x 6 tip at -0.6 passes it


def _stadium(x, y, a, b, r):
    ax, ay = a; bx, by = b
    dx, dy = bx - ax, by - ay
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return (x - ax - t * dx) ** 2 + (y - ay - t * dy) ** 2 <= r * r


def clip_head(x, y, z):
    """Solid in the head frame (+x +y corner)."""
    on = y <= Y_OUT
    strap = (np.abs(x - D[0]) <= STRAP_W / 2) & (y >= Y_IN) & (z >= TAB_Z0) & (z <= ARM_BOT_Z)
    leg1 = _stadium(x, y, D, P, LEG_R) & (z >= LEG1_Z0) & (z <= ARM_BOT_Z)
    leg2 = _stadium(x, y, D, T, LEG_R) & (z >= TAB_Z0) & (z <= TAB_Z1)
    # thin the tab's side facing the fan centre (the rib side): that edge sits RIB_WALL beyond the hole instead of
    # LEG_R from the D-T line; the outer side keeps its full width
    dx, dy = T[0] - D[0], T[1] - D[1]; L = np.hypot(dx, dy)
    side = ((x - D[0]) * dy - (y - D[1]) * dx) / L         # + on the fan-centre side of the D-T line
    leg2 &= side <= M4_HOLE / 2 + RIB_WALL
    s = on & (strap | leg1 | leg2)
    s &= ~((x - P[0]) ** 2 + (y - P[1]) ** 2 <= (M3_HOLE / 2) ** 2)
    s &= ~((np.abs(x - P[0]) <= NUT / 2) & (y <= P[1] + NUT / 2) & (z >= NUT_Z0) & (z <= NUT_Z1))
    s &= ~((x - T[0]) ** 2 + (y - T[1]) ** 2 <= (M4_HOLE / 2) ** 2)
    return s


# print-frame extents of one clip: px = head x, pz = head z, build h = Y_OUT - head y
PX0, PX1 = P[0] - LEG_R - 0.5, T[0] + LEG_R + 0.5
PZ0, PZ1 = TAB_Z0 - 0.5, ARM_BOT_Z + 0.5
H_TOP = Y_OUT - min(P[1], T[1]) + LEG_R + 0.5
SIZE_X, SIZE_Z = PX1 - PX0, PZ1 - PZ0
GAP_PLATE = 6.0


def _piece(mirror, k):
    def solid(x, h, z):
        hx = PX0 + x
        if mirror:
            hx = PX0 + (SIZE_X - x)           # mirror image: the clip for the +x -y / -x +y corners
        return clip_head(hx, Y_OUT - h, PZ0 + z)
    return implicit_piece(SIZE_X, H_TOP, SIZE_Z, solid, x0=k * (SIZE_X + GAP_PLATE) - 2 * (SIZE_X + GAP_PLATE),
                          z0=-SIZE_Z / 2)


PIECES = [_piece(m, k) for k, m in enumerate((False, False, True, True))]
