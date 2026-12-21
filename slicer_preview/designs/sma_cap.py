"""Dust cap for the SMA female bulkhead on the optic's top (2026-12-21): knurled, internal 1/4"-36 UNS-2B thread.

Non-critical (user): if it falls off, the rig is fine. The bulkhead stands ~6 mm of thread above the optic's flat
top (light handoff); the cap's thread is 6.2 deep so its rim seats on the top before it bottoms out.

Thread: 1/4"-36 (major 6.35, pitch 0.7056, 60 deg), RIGHT-hand. A 60 deg V with flat crests at the nut's minor
diameter (5.59). Fit is a guess for resin, so the plate carries three clearances on the diameter (FITS); the
winner goes in the default. ID: dots on the closed end, 1 = loosest.

Print: closed end on the plate, opening up, thread axis vertical. Frame (x, y up, z) is right-handed and the helix
is built in it, so the print is right-hand (a mirrored mapping would make a left-hand cap: see the plate-handedness
memory).
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.5                 # Siraya Ultra-Clear (calibrated 2026-12-20); fine for the blue blend too at 2.3
BOTTOM_EXPOSURE_S = 15.0

P = 25.4 / 36                    # 0.7056 pitch
H = 0.866 * P                    # sharp-V height
MAJOR, MINOR = 6.35, 5.59        # nominal bolt major, nut minor
FITS = (0.30, 0.45, 0.60)        # added to both diameters (resin holes print ~0.35 under)
DEPTH = 6.2                      # thread depth from the rim
END_T = 1.5                      # closed end
HEIGHT = END_T + DEPTH
R_GRIP, N_KNURL, KNURL_D = 5.4, 20, 0.6
CHAMF = 0.6                      # lead-in at the mouth
EF_H, EF_IN = 0.4, 0.25          # elephant's foot on the closed end's edge
GAP = 4.0


def cap(x, y, z, fit):
    """Local: axis at (R_OUT, R_OUT) in x-z, y up from the plate (closed end at y 0..END_T)."""
    ro = R_GRIP + KNURL_D
    X, Z = x - ro, z - ro
    r = np.sqrt(X * X + Z * Z)
    th = np.arctan2(X, Z)                                   # angle about +y: right-handed (z -> x -> y)
    # knurled outside: rounded vertical flutes, small foot inset
    r_out = R_GRIP + KNURL_D * (0.5 + 0.5 * np.cos(N_KNURL * th)) - EF_IN * max(EF_H - y, 0.0) / EF_H
    s = (r <= r_out) & (y <= HEIGHT)
    if y > END_T:
        r_maj = (MAJOR + fit) / 2; r_min = (MINOR + fit) / 2
        phase = np.mod(y / P - th / (2 * np.pi), 1.0)       # right-hand helix
        r_hole = np.maximum(r_min, r_maj - H * np.abs(2 * phase - 1))
        r_hole = np.maximum(r_hole, r_maj + 0.1 - (HEIGHT - y) * 1.0 if y > HEIGHT - CHAMF else r_hole)
        s &= r > r_hole
    # ID dots on the closed end (read from outside): n dots, 0.5 deep
    return s


def _with_dots(fn, n):
    def g(x, y, z):
        s = fn(x, y, z)
        if y < 0.5:
            ro = R_GRIP + KNURL_D
            for k in range(n):
                a = 2 * np.pi * k / 3
                cx, cz = ro + 2.6 * np.sin(a), ro + 2.6 * np.cos(a)
                s = s & ~((x - cx) ** 2 + (z - cz) ** 2 <= 0.45 ** 2)
        return s
    return g


SIZE = 2 * (R_GRIP + KNURL_D)
PIECES = [implicit_piece(SIZE, HEIGHT, SIZE, _with_dots(lambda x, y, z, f=f: cap(x, y, z, f), i + 1),
                         x0=-1.5 * (SIZE + GAP) + i * (SIZE + GAP), z0=-SIZE / 2) for i, f in enumerate(FITS)]
