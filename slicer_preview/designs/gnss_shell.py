"""GNSS shell v1 (2026-12-20): two-piece housing for the SparkFun GPS-RTK-SMA (ZED-F9P), glued to the rig's left side.

Board data: sketches/gnss_board_sketch.py (SparkFun's dimension drawing, mounted SMA up). User: M2.5 screws, square
nuts 3.8 wide x 1.7 thick, 10 mm from the back of the board to the top of the wires (wires cross the board to
the top-right exit), flat glue face (the user glues it to the top-right corner of the rig's left face, SMA up).

Board frame (mm): origin at the board centre, x right, y up (SMA edge), z out of the wall (z = 0 is the glue face).
  BASE  plate 0..2, rim lip 2..5 (the cover slides over it, friction fit), 4 standoffs 2..6 on the 38.1 square,
        M2.5 clearance through, square-nut pocket in each standoff opening toward the board centre (slide the nut in,
        screw down through the board). Board back at z 6 (clears the header pin tails), top at 7.6.
  COVER walls + lid, inside 47.6 square, lid underside at 16 (10 above the board back). Three U-slots open at the
        cover's rim: SMA (top edge, x +2.3, 9 wide for the nut), wire exit (top edge, right of the SMA, over the free
        PPS-SMA footprint), USB-C (bottom edge, x 4.6..13.3, sized for a plug).
CLOSURE (user, 2026-12-20): ONE screw. Right side: a tongue on the cover's rim hooks under a hood on the base; fit
        the cover tilted (left side up), tongue first, pivot it down. Left side: one foot, M2.5 x 6 down through
        the cover foot (45° gusset, bore for the head) into a captive square nut in the base foot.
Print: base glue-face down; cover lid-down (slots open upward, no overhangs except the 4 mm nut-pocket roofs).
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.3                 # clear blue + Tenacious, as light_optic_v1 / fan_clip
BOTTOM_EXPOSURE_S = 20.0

COMP = 0.35                      # resin holes print ~0.35 under

# ── board [SparkFun drawing] ──
B = 1.70 * 25.4 / 2              # 21.59 half-width
HOLE = 1.50 * 25.4 / 2           # 19.05
SMA_X = 2.3
USB_X0, USB_X1 = 4.6, 13.3
PPS_Y = 7.7

# ── stack ──
PLATE_T = 2.0
STANDOFF_TOP = 6.0               # board back
BOARD_T = 1.6
LID_IN = STANDOFF_TOP + 10.0     # 16.0: 10 mm from the board back (user)
LID_T = 2.0
TOP = LID_IN + LID_T             # 18.0

CAV = 2 * B + 1.2                # 44.38 inside the lip: 0.6 round the board
LIP_T, LIP_TOP = 1.5, 5.0
LIP_OUT = CAV + 2 * LIP_T        # 47.38
FIT = 0.12                       # per side, cover over the lip
COV_IN = LIP_OUT + 2 * FIT       # 47.62
WALL = 2.0
OUT = COV_IN + 2 * WALL          # 51.62, base plate the same

BOSS = 7.0                       # standoff square
SCREW = 2.9 + COMP               # M2.5 clearance
NUT_W, NUT_T = 3.8 + 0.4, 1.7 + 0.6   # v1 (+0.3 both) was tight on both (user): width +0.4; the thickness runs along the
                                      # build direction and the pocket roof is a 4 mm bridge that overcures and sags
                                      # (the fan clip's +0.3 pocket had both dimensions in the plate plane)
NUT_Z0 = PLATE_T + 0.9           # pocket 2.9 .. 5.2, 0.8 of standoff above it

# ── cover openings (z ranges measured from the glue face; all open down to the rim) ──
SMA_Z = STANDOFF_TOP + BOARD_T / 2          # edge-launch SMA centred on the board (assumed)
SMA_SLOT = (SMA_X - 4.5, SMA_X + 4.5, SMA_Z + 5.2)          # x0, x1, top (round top)
WIRE_SLOT = (SMA_X + 4.5 + 2.0, B - 1.0, LID_IN - 1.0)      # 8.8 .. 20.6, up to 15
USB_SLOT = ((USB_X0 + USB_X1) / 2 - 6.5, (USB_X0 + USB_X1) / 2 + 6.5, STANDOFF_TOP + BOARD_T + 5.5)


# ── closure: a screw foot on the left (-x), a tongue + hood on the right (+x), both at mid-height of the board ──
FOOT = 9.0                       # out from the plate edge
FOOT_W = 10.0
FOOT_HOLE_X = OUT / 2 + 4.5      # screw centre, 4.5 out from the wall
BASE_FOOT_TOP = 4.0              # base foot z 0..4, captive M2.5 square nut at 1.2..3.2 (pocket opens outward)
COV_FOOT_T = 2.5                 # cover foot z 4..6.5; M2.5 x 6 from the top: tip at z 0.5, hole floor at 0.3
CB_D = 5.6                       # screw-head access bore through the cover foot's 45° gusset
X_MIN = -OUT / 2 - FOOT

TONGUE_W, TONGUE_L, TONGUE_TIP = 12.0, 3.0, 0.8   # off the cover's right wall at its rim: a 45° wedge, 0.8 at the
TONGUE_T = TONGUE_TIP + TONGUE_L                    # tip, 3.8 at the wall (prints lid-down without a flat shelf)
HOOD_CLR = 0.25                                     # tongue to hood roof / sides
HOOD_POST = 2.5                                     # side posts of the hood
HOOD_ROOF_T = 1.2
HOOD_END = 1.0                                      # end wall beyond the tongue tip
HOOD_X0 = OUT / 2 + 1.5                             # roof starts 1.5 out from the cover wall: the wall leans out
                                                    # over it while the cover pivots in (tongue engages 1.5 mm)
HOOD_X1 = OUT / 2 + TONGUE_L + HOOD_CLR + HOOD_END  # 29.06
HOOD_ROOF_Z0 = PLATE_T + TONGUE_TIP + HOOD_CLR     # roof underside at the tongue tip; rises 45° toward the wall
HOOD_TOP = PLATE_T + TONGUE_T + HOOD_CLR + HOOD_ROOF_T   # 7.25 at the wall side


def _wedge_top(x):
    """Tongue top surface: 45°, highest at the cover wall."""
    return PLATE_T + TONGUE_TIP + (OUT / 2 + TONGUE_L - x)
X_MAX = HOOD_X1
SPAN = X_MAX - X_MIN


def _feet(x, y):
    return (x < -OUT / 2 + 0.01) & (x >= X_MIN) & (np.abs(y) <= FOOT_W / 2)


def _foot_hole(x, y, d):
    return (x + FOOT_HOLE_X) ** 2 + y ** 2 <= (d / 2) ** 2


def _hood(x, y, z):
    hw = TONGUE_W / 2 + HOOD_CLR
    floor = (x >= OUT / 2 - 0.01) & (x <= HOOD_X1) & (np.abs(y) <= hw + HOOD_POST) & (z <= PLATE_T)
    under = np.maximum(_wedge_top(x), PLATE_T + TONGUE_TIP) + HOOD_CLR
    cap = under + HOOD_ROOF_T
    posts = (x >= HOOD_X0) & (x <= HOOD_X1) & (np.abs(y) > hw) & (np.abs(y) <= hw + HOOD_POST) & (z <= cap)
    end = (x >= HOOD_X1 - HOOD_END) & (x <= HOOD_X1) & (np.abs(y) <= hw + HOOD_POST) & (z <= cap)
    roof = (x >= HOOD_X0) & (x <= HOOD_X1) & (np.abs(y) <= hw + HOOD_POST) & (z >= under) & \
           (z <= under + HOOD_ROOF_T + 0.0 * x)
    return floor | posts | end | roof


def _sq(x, y, half):
    return (np.abs(x) <= half) & (np.abs(y) <= half)


def base(x, y, z):
    plate = _sq(x, y, OUT / 2) & (z <= PLATE_T)
    lip = _sq(x, y, LIP_OUT / 2) & ~_sq(x, y, CAV / 2) & (z > PLATE_T) & (z <= LIP_TOP)
    # the lip is cut where the SMA and USB-C cross the board edge
    lip &= ~((y > 0) & (x >= SMA_SLOT[0]) & (x <= SMA_SLOT[1]))
    lip &= ~((y < 0) & (x >= USB_SLOT[0]) & (x <= USB_SLOT[1]))
    s = plate | lip
    feet = _feet(x, y) & (z <= BASE_FOOT_TOP)
    feet &= ~(_foot_hole(x, y, SCREW) & (z > 0.3))
    # captive nut, slides in from the foot's outer end
    feet &= ~((np.abs(y) <= NUT_W / 2) & (-x >= FOOT_HOLE_X - NUT_W / 2) & (z >= NUT_Z0 - 2.0)
              & (z <= NUT_Z0 - 2.0 + NUT_T))
    s |= feet | _hood(x, y, z)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * HOLE, sy * HOLE
            boss = _sq(x - cx, y - cy, BOSS / 2) & _sq(x, y, CAV / 2 + LIP_T) & (z > PLATE_T) & (z <= STANDOFF_TOP)
            s |= boss
            s &= ~(((x - cx) ** 2 + (y - cy) ** 2 <= (SCREW / 2) ** 2) & (z > 0.6))   # 0.6 floor: glue can't wick in
            # nut pocket, open toward the board centre along x
            pocket = (np.abs(y - cy) <= NUT_W / 2) & (z >= NUT_Z0) & (z <= NUT_Z0 + NUT_T) & \
                     (sx * (x - cx) <= NUT_W / 2) & (sx * (x - cx) >= -BOSS)
            s &= ~pocket
    return s


def _slot(x, z, x0, x1, ztop, round_top=False):
    s = (x >= x0) & (x <= x1) & (z <= ztop)
    if round_top:
        r = (x1 - x0) / 2
        xc = (x0 + x1) / 2
        s = (x >= x0) & (x <= x1) & (z <= ztop - r) | ((x - xc) ** 2 + (z - (ztop - r)) ** 2 <= r * r)
    return s


def cover(x, y, z):
    shell = _sq(x, y, OUT / 2) & (z >= PLATE_T) & (z <= TOP) & ~(_sq(x, y, COV_IN / 2) & (z < LID_IN))
    top_wall = y > COV_IN / 2 - 0.01
    bot_wall = y < -COV_IN / 2 + 0.01
    shell &= ~(top_wall & _slot(x, z, *SMA_SLOT, round_top=True))
    shell &= ~(top_wall & _slot(x, z, *WIRE_SLOT))
    shell &= ~(bot_wall & _slot(x, z, *USB_SLOT))
    # feet: a pad on the base foot plus a 45° gusset up the wall (prints lid-down without supports), with a
    # vertical bore down to the pad for the screw head
    ax = -x
    pad = _feet(x, y) & (z >= BASE_FOOT_TOP) & (z <= BASE_FOOT_TOP + COV_FOOT_T)
    gusset = _feet(x, y) & (z > BASE_FOOT_TOP + COV_FOOT_T) & (z <= BASE_FOOT_TOP + COV_FOOT_T + (-X_MIN - ax))
    foot = (pad | gusset) & ~(_foot_hole(x, y, SCREW)) & ~(_foot_hole(x, y, CB_D) & (z > BASE_FOOT_TOP + COV_FOOT_T))
    tongue = (x >= OUT / 2 - 0.01) & (x <= OUT / 2 + TONGUE_L) & (np.abs(y) <= TONGUE_W / 2) & \
             (z > PLATE_T) & (z <= _wedge_top(x))
    return shell | foot | tongue


GAP_PLATE = 8.0
H = OUT / 2


# Plate frame: the viewer and printer are right-handed as (x, y up, z), so (plate x, plate z, up) is LEFT-handed:
# board y must map to -plate z when board z (out of the wall) maps to up. v1 (printed 2026-12-20) had board y = +plate z
# on the base (and the matching flip on the cover), so both parts came out mirrored left-right (user: SMA, USB-C and
# the PPS exit all on the wrong side). v2 fixes the handedness; both parts must be reprinted.


def _base_piece():
    return implicit_piece(SPAN, TOP, OUT, lambda x, h, z: base(x + X_MIN, H - z, h),
                          x0=-SPAN - GAP_PLATE / 2, z0=-H)


def _cover_piece():
    # printed lid down: build height h = TOP - z; plate z axis = -y (flip about x)
    return implicit_piece(SPAN, TOP - PLATE_T, OUT, lambda x, h, z: cover(x + X_MIN, z - H, TOP - h),
                          x0=GAP_PLATE / 2, z0=-H)


PIECES = [_base_piece(), _cover_piece()]
