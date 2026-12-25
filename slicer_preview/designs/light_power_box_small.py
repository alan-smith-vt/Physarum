"""Plate: light_power_box clamp frame + buck bracket (the two green parts), both flat, nut pockets on the plate.

Z_TRIM comes off the plate-side face because flat prints grow ~0.4 in z (v4 floor 3.4 vs 3.0; these are smaller).
Elephant's foot: the first EF_H is eroded by up to EF_IN, which also flares the nut pockets' mouths.
Smoky black + Tenacious 75/25.
"""
import numpy as np
from geometry import implicit_piece
from designs import light_power_box as P

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = P.EXPOSURE_S, P.BOTTOM_EXPOSURE_S
Z_TRIM, EF_H, EF_IN, GAP = 0.3, 0.8, 0.45, 8.0   # v2: 0.5 / 0.3 was not enough (user: nuts did not go in)


def footed(fn):
    def f(px, h, pz):
        e = EF_IN * (EF_H - h) / EF_H
        if e <= 0:
            return fn(px, h + Z_TRIM, pz)
        return (fn(px - e, h + Z_TRIM, pz - e) & fn(px + e, h + Z_TRIM, pz - e)
                & fn(px - e, h + Z_TRIM, pz + e) & fn(px + e, h + Z_TRIM, pz + e))
    return f


_, (fx0, fx1, fy0, fy1, fz0, fz1) = P.PARTS['frame']
fz1 = fz0 + 6.0                              # as drawn; PARTS['frame'] is the printed (thinner) part
_, (cx0, cx1, cy0, cy1, cz0, cz1) = P.PARTS['carrier']
FL, FW, CL, CW = fy1 - fy0, fx1 - fx0, cx1 - cx0, cz1 - cz0
LEFT = -(FL + GAP + CL) / 2

PIECES = [
    # frame: plate (x, up, z) = assembly (y, z, x), a cyclic permutation = proper rotation
    implicit_piece(FL, fz1 - fz0 - Z_TRIM, FW, footed(lambda px, h, pz: P.frame_drawn(pz + fx0, px + fy0, h + fz0)),
                   x0=LEFT, z0=-FW / 2),
    # bracket on its back: plate (x, up, z) = assembly (x, y, z), no rotation at all
    implicit_piece(CL, cy1 - cy0 - Z_TRIM, CW, footed(lambda px, h, pz: P.carrier(px + cx0, h + cy0, pz + cz0)),
                   x0=LEFT + FL + GAP, z0=-CW / 2),
]
