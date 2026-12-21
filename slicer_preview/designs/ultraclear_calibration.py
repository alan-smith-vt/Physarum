"""Siraya Tech Craft Ultra-Clear calibration plate (2026-12-20): exposure test + optic texture coupons, one print.

  left:  designs/exposure_test.py, 6 cells at 100..50 % of EXPOSURE_S (pixel gray), full-dose bases
  right: designs/optic_texture_coupon.py, 6 diffuser walls (A..F), full dose
Bottom exposure: one value per file. This plate's small bases say little about the optic's Ø70 cap (see the
light handoff: a Ø70 disc test gives a lower bound, then add a safety factor).

    python generate.py ultraclear_calibration ; python to_goo.py ultraclear_calibration --gpu
"""
from designs import exposure_test as E
from designs import optic_texture_coupon as C
from modifiers import apply_grayscale

SUPPORTS = False
# Uncalibrated resin (2026-12-20, user: "similar to blue but maybe a bit less"): the cells bracket the blue blend's
# 2.3 s from above and run down to half: 2.5 / 2.25 / 2.0 / 1.75 / 1.5 / 1.25 s. A clear resin with no pigment
# usually wants less than the tinted blend, so the winner is expected in the 1.75-2.25 s cells.
EXPOSURE_S = 2.5
BOTTOM_EXPOSURE_S = 15.0         # small bases only; the optic's own bottom exposure comes from the Ø70 disc test
COUPON_DOSE = 0.85               # coupons at ~2.1 s: a bit under blue, so the 0.15 mm ridges aren't blurred by bleed

_coupons = C.pieces(x0=48.0, z0=-(2 * C.BASE_D + C.GAP + 4.0) / 2)
for _p in _coupons:
    apply_grayscale(_p, round(255 * COUPON_DOSE))
PIECES = list(E.PIECES) + _coupons
