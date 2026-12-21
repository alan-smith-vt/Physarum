"""Optic diffuser texture coupons (2026-12-20), printed with the Siraya Ultra-Clear calibration set.

Question: is the optic's lenticular texture (0.4 mm pitch, 0.15 mm rounded ridges) enough diffusion in clear resin,
where the old clear-blue + Tenacious blend also scattered inside the wall? Each coupon is a 2 mm wall standing up,
as the sleeve prints (rings = ridges along the layers, flutes = vertical ridges), 16 wide x 16 tall on a base pad.
Hold each over the LED (low dim, through a phone camera) and compare how much of the emitter shows through.

    A  rings 0.15 out + flutes 0.15 in      today's sleeve
    B  rings 0.20 out + flutes 0.20 in      half-round ridges (steepest at this pitch)
    C  rings 0.20 out + bumps 0.20 in       crossed: rings one side, 2-D bumps the other (user, 2026-12-20)
    D  bumps 0.20 out (hex 0.5), smooth in   2-D texture, one side
    E  bumps both sides                      2-D texture, both
    F  smooth both sides                     sand / bead-blast it; the no-texture reference
ID: notches on the wall's top edge, 1 (A) .. 6 (F). Bumps: half-ellipsoid h 0.2 on a 0.5 mm hex grid.

Standalone: python generate.py optic_texture_coupon. With the exposure test: designs/ultraclear_calibration.py.
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.5                 # placeholder: the calibration plate sets the real value
BOTTOM_EXPOSURE_S = 20.0

W, H, T = 16.0, 16.0, 2.0        # wall
PITCH = 0.4
BUMP_P = 0.5
BASE_D, BASE_T = 8.0, 1.5        # pad under the wall (depth across the wall, thickness)
GAP = 3.0
TEX_PAD = 0.3                    # room for texture outside the nominal wall

#            out-rings out-bumps in-flutes in-bumps  (heights, mm; 0 = smooth)
VARIANTS = [(0.15, 0.0, 0.15, 0.0),
            (0.20, 0.0, 0.20, 0.0),
            (0.20, 0.0, 0.0, 0.20),
            (0.0, 0.20, 0.0, 0.0),
            (0.0, 0.20, 0.0, 0.20),
            (0.0, 0.0, 0.0, 0.0)]


def _ridge(s, h):
    q = (np.mod(s, PITCH) - PITCH / 2) / (PITCH / 2)
    return h * np.sqrt(np.clip(1 - q * q, 0, 1))


def _bumps(a, b, h):
    """Hex array of half-ellipsoid bumps, radius BUMP_P / 2, on the (a, b) face coordinates."""
    if h <= 0:
        return a * 0.0
    p = BUMP_P; ry = p * np.sqrt(3)          # hex grid = two rectangular p x ry lattices, offset by half a cell
    best = None
    for oa, ob in ((0.0, 0.0), (0.5, 0.5)):
        da = (a / p - oa - np.round(a / p - oa)) * p
        db = (b / ry - ob - np.round(b / ry - ob)) * ry
        d2 = da * da + db * db
        best = d2 if best is None else np.minimum(best, d2)
    r = p / 2
    return h * np.sqrt(np.clip(1 - best / (r * r), 0, 1))


def wall(x, y, z, v):
    """x across the wall, y up from the pad top, z through it (0..T nominal, - = outside)."""
    ro, bo, fi, bi = v
    out_h = _ridge(y, ro) + _bumps(x, y, bo)      # rings follow the layers (y)
    in_h = _ridge(x, fi) + _bumps(x, y, bi)       # flutes run vertical (vary along x)
    s = (z >= -out_h) & (z <= T + in_h) & (y <= H)
    return s


def coupon(x, y, z, k):
    """Local piece coords: x 0..W, y build, z 0..BASE_D; the wall is centred in z."""
    zc = z - (BASE_D - T) / 2
    pad = (y <= BASE_T)
    w = wall(x, y - BASE_T, zc, VARIANTS[k]) & (y > BASE_T)
    # ID notches on the top edge: k + 1 notches, 1 mm wide, 0.8 deep
    yt = y - BASE_T
    for n in range(k + 1):
        cx = 2.0 + 2.0 * n
        w &= ~((np.abs(x - cx) <= 0.5) & (yt > H - 0.8))
    return pad | w


def pieces(x0, z0, cols=3):
    out = []
    for k in range(len(VARIANTS)):
        r, c = divmod(k, cols)
        out.append(implicit_piece(W, BASE_T + H, BASE_D, lambda x, y, z, k=k: coupon(x, y, z, k),
                                  x0=x0 + c * (W + GAP), z0=z0 + r * (BASE_D + GAP + 4.0)))
    return out


PIECES = pieces(-(3 * W + 2 * GAP) / 2, -(2 * BASE_D + GAP + 4.0) / 2)
