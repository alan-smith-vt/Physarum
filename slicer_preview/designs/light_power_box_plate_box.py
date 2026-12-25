"""Plate: light_power_box box, floor down, no supports. Smoky black + Tenacious 75/25. See light_power_box_plates."""
from designs import light_power_box as P
from designs.light_power_box_plates import Z_TRIM, piece, size

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = P.EXPOSURE_S, P.BOTTOM_EXPOSURE_S
PIECES = [piece('box', -size('box')[0] / 2)]


def __getattr__(name):                       # layers are built only when the viewer asks (generate.py), not for export
    if name == 'OVERLAYS':
        from designs.light_power_box_parts import plate_overlays
        return plate_overlays('box', Z_TRIM, ('frame', 'carrier', 'cover'))
    raise AttributeError(name)
