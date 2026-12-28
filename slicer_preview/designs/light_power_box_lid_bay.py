"""Plate: wire-bay lid in Ultra-Clear, printed first: fine bumps on the left, coarse on the right, a smooth patch for the clear coat."""
from designs import light_power_box_lids as L

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = L.EXPOSURE_S, L.BOTTOM_EXPOSURE_S
PIECES = [L.piece(False)]
