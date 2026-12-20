"""Last clear-blue plate (2026-12-20): GNSS shell v2 (base + cover) and 4 figure-8 spacers.

    python generate.py blue_closeout_plate ; python to_goo.py blue_closeout_plate --gpu
"""
from designs import gnss_shell as G
from designs import figure8_spacer as F8

SUPPORTS = False
EXPOSURE_S = 2.3                 # clear blue + Tenacious
BOTTOM_EXPOSURE_S = 20.0

PIECES = [G._base_piece(), G._cover_piece()] + F8.pieces(-(4 * F8.L + 3 * 4.0) / 2, -G.OUT / 2 - 6.0 - F8.W)
