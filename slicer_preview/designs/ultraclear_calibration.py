"""Siraya Tech Craft Ultra-Clear calibration plate (2026-12-20): exposure test + optic texture coupons, one print.

  left:  designs/exposure_test.py, 6 cells at 100..50 % of EXPOSURE_S (pixel gray), full-dose bases
  right: designs/optic_texture_coupon.py, 6 diffuser walls (A..F), full dose
Bottom exposure: one value per file. This plate's small bases say little about the optic's Ø70 cap (see the
light handoff: a Ø70 disc test gives a lower bound, then add a safety factor).

    python generate.py ultraclear_calibration ; python to_goo.py ultraclear_calibration --gpu
"""
from designs import exposure_test as E
from designs import optic_texture_coupon as C

SUPPORTS = False
EXPOSURE_S = 2.5                 # 100 % cell. TODO: Siraya's listed time for this printer, if known
BOTTOM_EXPOSURE_S = 20.0

PIECES = list(E.PIECES) + C.pieces(x0=48.0, z0=-(2 * C.BASE_D + C.GAP + 4.0) / 2)
