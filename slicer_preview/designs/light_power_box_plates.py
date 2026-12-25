"""Shared plate set-up for the big light_power_box parts (box / tray / covers): flat, assembly z up.

plate (x, up, z) = assembly (y, z, x), a cyclic permutation = proper rotation (no mirror).
z_trim comes off the plate-side face (flat prints grow in z: v4 floor 3.4 vs 3.0). 0 here: the green plates
(light_power_box_small, 2.7 in the file) printed 2.5-2.6 (user, 2026-12-24), so smoky at 2.8 s did not grow at all.
"""
from geometry import implicit_piece
from designs import light_power_box as P

EF_H, EF_IN = 0.8, 0.45       # as light_power_box_small v2
Z_TRIM = 0.0


def footed(fn, trim, keep=None):
    """Elephant's-foot inset of the outline, holes and pockets over the first EF_H. keep: the solid-load-path mask; the gyroid
    panes (outside it) are left at full thickness, or the inset would erase their ~1 mm sheets on the plate."""
    def f(px, h, pz):
        e, z = EF_IN * (EF_H - h) / EF_H, h + trim
        s = fn(px, z, pz)
        if e <= 0:
            return s
        g = fn if keep is None else (lambda a, q, b: fn(a, q, b) | ~keep(a, q, b))
        return s & g(px - e, z, pz - e) & g(px + e, z, pz - e) & g(px - e, z, pz + e) & g(px + e, z, pz + e)
    return f


def size(name):
    _, (x0, x1, y0, y1, _, _) = P.PARTS[name]
    return y1 - y0, x1 - x0


def piece(name, left, trim=Z_TRIM):
    fn, (x0, x1, y0, y1, z0, z1) = P.PARTS[name]
    k = dict(box=P.keep_box, tray=P.keep_tray).get(name)
    kp = k and (lambda px, h, pz: k(pz + x0, px + y0, h + z0))
    return implicit_piece(y1 - y0, z1 - z0 - trim, x1 - x0,
                          footed(lambda px, h, pz: fn(pz + x0, px + y0, h + z0), trim, kp), x0=left, z0=-(x1 - x0) / 2)
