"""light_power_box ASSEMBLED, for checking fit by eye: box + tray as voxels, everything else as toggleable layers.
    python generate.py light_power_box_assembly      viewer: /powerasm   (O: all layers, click one or a group)
"""
from designs import light_power_box as P
from designs.light_power_box_parts import overlays
from geometry import implicit_piece

SUPPORTS = False
XC, YC = 68.5, 69.0                          # centre of the footprint


def _p(name):
    fn, (x0, x1, y0, y1, z0, z1) = P.PARTS[name]
    return implicit_piece(y1 - y0, z1 - z0, x1 - x0, lambda px, h, pz: fn(pz + x0, px + y0, h + z0),
                          x0=y0 - YC, y0=float(z0), z0=x0 - XC)


PIECES = [_p('tray'), _p('box')]
OVERLAYS = overlays('asm', -YC, 0.0, -XC, ('frame', 'carrier', 'cover', 'bay_cover'))
