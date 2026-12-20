"""Figure-8 spacers (2026-12-20): replace the 6 mm aluminium spacers between the cage standoffs (60 mm) and the cross
plate, and give the LED stack's 100 mm standoffs their own M4 holes, so the LED stack comes off with 4 screws without
touching the lidar cage.

Stack per corner (user): cage M4 down through the cross plate + this spacer into the 60 mm cage standoff; a second M4
up from below through this spacer into the 100 mm LED standoff. Both clamp through the resin (it will creep: metal
later, see the light handoff); no threads in the part.

Hole spacing (solved, rig frame, centre = cage axis):
  cage holes on the 80 x 80 square: C = (+-40, +-40), r 56.57
  LED posts = the fan's 82.5 x 82.5 holes, r 58.34, turned about the rig centre by ROT_DEG so each post clears the
  cross plate's corner pad (R6) with a Ø7 standoff: |P - C| >= 6 + 3.5 + 0.5 = 10 needs >= 9.8 deg; ROT_DEG = 11
  gives SPACING = 11.15 mm (1.15 mm margin). The post then sits 11.1 mm off the cross plate's diagonal arm (needs
  4 + 3.5). The same rotation at every corner, so all four spacers are identical (no mirrored pair).
  The LED head ends up turned 11 deg about the rig axis relative to the cage.

Print: flat, 6 mm tall, holes vertical (XY-accurate). Holes +RESIN_HOLE_COMP.
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.3                 # clear blue + Tenacious
BOTTOM_EXPOSURE_S = 20.0

RESIN_HOLE_COMP = 0.35
T = 6.0                          # replaces the 6 mm spacer
CAGE = 40.0                      # +-, 80 mm square
FAN_HOLE = 82.5 / 2              # +-, fan / LED post square
ROT_DEG = 11.0

_t = np.radians(45.0 + ROT_DEG)
_r = FAN_HOLE * np.sqrt(2)
P = np.array([_r * np.cos(_t), _r * np.sin(_t)])      # LED post, +x +y corner
C = np.array([CAGE, CAGE])
SPACING = float(np.linalg.norm(P - C))                # 11.15

R_END = 5.5                      # round ends: covers the Ø7 standoffs and M4 button heads (Ø7.6)
HOLE_D = 4.5 + RESIN_HOLE_COMP
EF_H, EF_IN = 0.5, 0.3           # small elephant's-foot inset on the plate face

L = SPACING + 2 * R_END
W = 2 * R_END


def spacer(x, y, z):
    """Local: x along the two holes (cage hole at R_END, LED hole at R_END + SPACING), z across, y up."""
    inset = EF_IN * max(EF_H - y, 0.0) / EF_H
    cx0, cx1, cz = R_END, R_END + SPACING, R_END
    t = np.clip(x, cx0, cx1)
    body = (x - t) ** 2 + (z - cz) ** 2 <= (R_END - inset) ** 2
    holes = ((x - cx0) ** 2 + (z - cz) ** 2 <= (HOLE_D / 2) ** 2) | ((x - cx1) ** 2 + (z - cz) ** 2 <= (HOLE_D / 2) ** 2)
    return body & ~holes & (y <= T)


def pieces(x0, z0, n=4, gap=4.0):
    return [implicit_piece(L, T, W, spacer, x0=x0 + k * (L + gap), z0=z0) for k in range(n)]


PIECES = pieces(-(4 * L + 3 * 4.0) / 2, -W / 2)
