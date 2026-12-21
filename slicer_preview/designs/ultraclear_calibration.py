"""Siraya Tech Craft Ultra-Clear calibration plate (2026-12-20): exposure ladder + optic texture coupons, one print.

  top:    designs/siraya_exposure_test.py: six copies of Siraya Tech's V5 test model, A..F = 100..50 % of EXPOSURE_S
          (pixel gray), letter engraved in each model's ID area
  bottom: designs/optic_texture_coupon.py: six diffuser walls (A..F, notches 1..6), at COUPON_DOSE
Bottom exposure: one value per file. This plate's bases say little about the optic's Ø70 cap (see the light
handoff: a Ø70 disc test gives a lower bound, then add a safety factor).

CPU export only (the --gpu path ignores per-piece gray):  python to_goo.py ultraclear_calibration
"""
from designs import siraya_exposure_test as S
from designs import optic_texture_coupon as C
from modifiers import apply_grayscale

SUPPORTS = False
# Uncalibrated resin (user: "similar to blue but maybe a bit less"): 2.5 / 2.25 / 2.0 / 1.75 / 1.5 / 1.25 s brackets
# the blue blend's 2.3 s from above; a clear resin with no pigment usually wants less.
EXPOSURE_S = 2.5
BOTTOM_EXPOSURE_S = 15.0
COUPON_DOSE = 0.85               # ~2.1 s: a bit under blue, so the 0.15 mm ridges aren't blurred by bleed

_siraya, (_w, _d) = S.pieces(-(3 * 48.73 + 2 * S.GAP) / 2, -13.5)          # z -13.5 .. 58.3
_coupons = C.pieces(x0=-(3 * C.W + 2 * C.GAP) / 2, z0=-57.0)                # z -57 .. -34
for _p in _coupons:
    apply_grayscale(_p, round(255 * COUPON_DOSE))
PIECES = _siraya + _coupons
