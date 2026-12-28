"""Plate: main lid in Ultra-Clear with the display window (~10,400 mm2, over the 8,000 rule: nothing prints above it; pry tab)."""
from designs import light_power_box_lids as L

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = L.EXPOSURE_S, L.BOTTOM_EXPOSURE_S
PIECES = [L.piece(True)]
