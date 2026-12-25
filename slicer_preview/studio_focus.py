"""True print voxels (14 x 19 x 50 um) of a DESIGN in a small box, straight from its solid functions: what to_goo.py would make there.
    python studio_focus.py <design> x y z half out.npz [nosupports]        (mm, in the viewer's frame; run by studio.py)"""
import sys
import numpy as np
from compose import load_design
PX, PZ, LY = .014, .019, .05

def grid(c, half, p):
    a, b = int(np.floor((c - half) / p)), int(np.ceil((c + half) / p)); return a, b - a

if __name__ == '__main__':
    name, x, y, z, half, out = sys.argv[1], *map(float, sys.argv[2:6]), sys.argv[6]
    P = [p for p in load_design(name).PIECES if not (sys.argv[7:] and p.get('support'))]; bad = [p for p in P if 'solid_fn' not in p]
    if bad: sys.exit(f'{len(bad)} piece(s) of {name} have no formula to evaluate at print resolution; make the .goo and focus on that')
    (i0, n), (k0, m), (j0, l) = grid(x, half, PX), grid(z, half, PZ), grid(y, half, LY)
    if j0 < 0: l += j0; j0 = 0
    v = np.zeros((l, m, n), np.uint8); X = (np.arange(i0, i0 + n) + .5) * PX; Z = (np.arange(k0, k0 + m) + .5) * PZ
    import printer
    for p in P:
        sx, sy, sz = p['W'] * printer.PX_MM, p['N_SLICES'] * printer.LY_MM, p['H'] * printer.PZ_MM
        a, c = X - p['OFFSET_X_MM'], Z - p['OFFSET_Z_MM']; ins = ((a >= 0) & (a <= sx))[None, :] & ((c >= 0) & (c <= sz))[:, None]
        if ins.any():
            for j in range(l):
                h = (j0 + j + .5) * LY - p['OFFSET_Y_MM']
                if 0 <= h <= sy: v[j] |= (np.broadcast_to(p['solid_fn'](a[None, :], float(h), c[:, None]), ins.shape) & ins).astype(np.uint8) * 255
    np.savez(out, v=v, o=[i0 * PX, j0 * LY, k0 * PZ])
