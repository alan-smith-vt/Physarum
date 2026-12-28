"""Plate: both clear lids of the power box, flat, Ultra-Clear. ~12,800 mm2 in one layer (over the 8,000 rule; user's call): nothing prints above."""
from designs import light_power_box_lids as L

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = L.EXPOSURE_S, L.BOTTOM_EXPOSURE_S
A, B, GAP = L.MAIN[3] - L.MAIN[2], L.BAY[3] - L.BAY[2], 6.0
PIECES = [L.piece(True, -(A + GAP + B) / 2), L.piece(False, (A + GAP + B) / 2 - B)]
