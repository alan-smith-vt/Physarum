"""Nut / screw test before the 10 h print: two real chunks of light_power_box_mono in its print direction (~35 min, smoky 75/25).
Left: clamp frame post (nut slides in from the side). Right: main cover corner (nut slides in from the inside)."""
from designs import light_power_box as P, light_power_box_mono as M
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = M.EXPOSURE_S, M.BOTTOM_EXPOSURE_S
A, B = P.FR_BOSS[0], P.COV_HOLES[1]


def chunk(x0, x1, y0, y1, z0, z1, left):
    return implicit_piece(x1 - x0, y1 - y0, z1 - z0, lambda x, h, z: M.mono(x + x0, h + y0, z + z0), x0=left, z0=-(z1 - z0) / 2)


PIECES = [chunk(A[0] - 4.6, M.X1, A[1] - 4.5, A[1] + 4.5, P.ZD - 12, P.ZD - 0.3, -20.0),
          chunk(M.X1 - P.W - P.CB, M.X1, M.YP, M.YP + P.CB, P.ZW - 11, P.ZW, 6.0)]
