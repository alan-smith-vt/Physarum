"""Plate: light_power_box main cover + wire-bay cover, flat, in Siraya Ultra-Clear (ultraclear_calibration doses)."""
from designs.light_power_box_plates import piece, size

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = 2.5, 15.0
GAP = 6.0
LEFT = -(size('cover')[0] + GAP + size('bay_cover')[0]) / 2
PIECES = [piece('cover', LEFT, 0.0), piece('bay_cover', LEFT + size('cover')[0] + GAP, 0.0)]
