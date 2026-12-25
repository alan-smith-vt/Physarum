"""Reference STLs of everything that goes in light_power_box, as toggleable, grouped viewer overlays.

Outlines and holes: user measurements, Mean Well drawing. Placement of the small stuff ON the boards (display, relay,
terminals, caps...), the adapter's rocker, the battery's shape and the pot's nub: read off photos, +-2 mm.
    overlays(names=None, dx, dy, dz)   assembly (x, y, z) -> design / print frame (y + dx, z + dy, x + dz)
"""
import struct
from pathlib import Path
import numpy as np
from designs import light_power_box as P

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / 'slicer_preview' / 'out' / 'overlays_powerbox'


def block(x0, x1, y0, y1, z0, z1):
    v = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return np.array([v[list(t)] for a, b, c, d in q for t in ((a, b, c), (a, c, d))])


def cyl(p, q, r, n=28, r2=None):
    p, q = np.asarray(p, float), np.asarray(q, float)
    w = (q - p) / np.linalg.norm(q - p)
    u = np.cross(w, (1, 0, 0) if abs(w[0]) < .9 else (0, 1, 0)); u /= np.linalg.norm(u); v = np.cross(w, u)
    t = np.linspace(0, 2 * np.pi, n + 1)
    c = np.outer(np.cos(t), u) + np.outer(np.sin(t), v)
    a, b = p + r * c, q + (r if r2 is None else r2) * c
    return np.concatenate([[(a[i], a[i + 1], b[i + 1]), (a[i], b[i + 1], b[i]), (p, a[i + 1], a[i]), (q, b[i], b[i + 1])]
                           for i in range(n)])


def tube(pts, r, n=14):
    """Smooth wire through pts (Catmull-Rom), as short overlapping cylinders."""
    p = np.array([pts[0], *pts, pts[-1]], float); out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, 9)[:-1]:
            out.append(.5 * (2 * p[i] + (p[i + 1] - p[i - 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t * t
                             + (3 * p[i] - p[i - 1] - 3 * p[i + 1] + p[i + 2]) * t ** 3))
    out.append(p[-1])
    return np.concatenate([cyl(a, b + (b - a) * .05, r, n) for a, b in zip(out, out[1:]) if np.linalg.norm(b - a) > 1e-6])


def build():
    """{name: (group, label, color, opacity, triangles)} in the assembly frame."""
    p = {}

    def add(name, group, label, color, *m, op=1.0):
        p[name] = (group, label, color, op, np.concatenate(m))
    zf, ya = P.ZF, P.AD_L
    m = P.AD_W / 2
    # ── battery side ──
    g = 'Adapter'
    add('adapter', g, 'DeWalt adapter', '#e8a90c', block(0, P.AD_W, 0, ya, zf, zf + P.AD_H), op=.55)
    add('rocker', g, 'rocker switch', '#222222', block(16.2, 39.2, ya, ya + 2, zf + 2.4, zf + 19), block(18, 37, ya + 2, ya + 4.5, zf + 5, zf + 16.5))
    g = 'Battery (8 Ah)'
    add('battery', g, 'battery (shape from photos)', '#ffcc22', block(m - 43.18, P.PACK_X, -52, ya + 13, zf + P.PACK_Z, zf + 103),
        block(1, P.AD_W - 1, 0, ya, zf + P.AD_H, zf + P.PACK_Z), op=.3)
    add('latch', g, 'release end, widest estimate', '#ff8844', block(m - 36.5, m + 36.5, -45, -.5, zf + 15, zf + P.PACK_Z), op=.3)
    # ── driver ──
    g = 'Driver (LDH-65)'
    x0, y0 = P.DX, P.DY
    add('driver', g, 'driver body', '#3a3f46', block(x0, x0 + P.DR_W, y0, y0 + P.DR_L, zf, P.ZD), op=.75)
    names = ('in_red', 'in_blk', 'dim_white', 'dim_blue', 'out_red', 'out_blk')
    cols = ('#d62728', '#111111', '#f0f0f0', '#2255dd', '#d62728', '#111111')
    labs = ('Vin+ red', 'Vin- black', 'DIM- white', 'DIM+ blue', 'LED+ red', 'LED- black')
    for (x, y), n, c, l in zip(P.DR_WIRES, names, cols, labs):
        s = -1 if y < P.CY else 1
        y2 = y0 - 7 if s < 0 else y0 + P.DR_L + .5
        add('drv_' + n, g, l, c, tube([(x, y, P.ZD - 1), (x, y, P.ZD + 3.5), (x, (y + y2) / 2 + s * 1.5, P.ZD + 5.5), (x, y2, P.ZD + 3)], 1.2))
    # ── cutoff: terminals to the right wall; IN is the pair nearer the fuse, OUT nearer the pot ──
    g = 'Cutoff board'
    z = P.ZD + P.FR_T + P.FR_SO
    z -= P.LOSS
    cx, cy, t = P.CC, P.CCY, z + 1.6
    add('cut_pcb', g, 'board 57 x 42', '#1f5fbf', block(cx - 21, cx + 21, cy - 28.5, cy + 28.5, z, t))
    add('cut_disp', g, 'display', '#c9ced6', block(cx - 9, cx + 5, cy - 20, cy + 3, t, t + 8))
    add('cut_relay', g, 'relay', '#1b1b1b', block(cx + 5.5, cx + 20.5, cy - 8, cy + 11, t, z + P.CO_H))
    add('cut_in', g, 'terminal IN (battery)', '#2ca25f', block(cx + 11.5, cx + 21, cy + 13, cy + 23, t, t + 10))
    add('cut_out', g, 'terminal OUT (driver, buck)', '#66c2a4', block(cx + 11.5, cx + 21, cy - 20, cy - 10, t, t + 10))
    add('cut_misc', g, 'buttons, coil, capacitor', '#b07a2a', *[block(cx - 19, cx - 13, a, a + 6, t, t + 5) for a in (cy - 17, cy - 7)],
        cyl((cx - 14, cy + 12, t + 6), (cx - 14, cy + 20, t + 6), 6), cyl((cx, cy + 14, t), (cx, cy + 14, t + 12), 5))
    # ── buck on its bracket ──
    g = 'Buck'
    by, bx, bz = P.CAR_Y0 + P.CAR_T + 3, P.BKX, P.BKZ
    hole = lambda s: s
    add('buck_pcb', g, 'board 45 x 21', '#1f3f9f', block(bx - 22.5, bx + 22.5, by, by + 1.6, bz - 10.5, bz + 10.5))
    add('buck_parts', g, 'capacitors, coil, chip', '#9aa0a8', *[cyl((bx + s * 14.5, by + 1.6, bz - s * 1.5), (bx + s * 14.5, by + 12, bz - s * 1.5), 4) for s in (-1, 1)],
        block(bx - 10, bx + 1, by + 1.6, by + 8, bz - 10, bz + 1), block(bx + 1, bx + 10, by + 1.6, by + 6, bz - 5, bz + 4))
    add('buck_trim', g, 'trimmer', '#2b6fe0', block(bx - 9, bx + 1, by + 1.6, by + 11.4, bz + 5, bz + 10.5))
    # ── fuse holder, standing on edge, cap up ──
    g = 'Fuse'
    fy = (P.FUY + P.FUY + P.FU_T) / 2; fx = P.FUX
    add('fuse', g, 'holder 40 x 33 x 16', '#26282b', block(fx + 8, fx + 41, P.FUY, P.FUY + P.FU_T, zf, zf + 22), block(fx + 9.5, fx + 39.5, P.FUY + 1.5, P.FUY + P.FU_T - 1.5, zf + 22, zf + P.FU_H), op=.8)
    add('fuse_boots', g, 'wire boots', '#444444', cyl((fx, fy, zf + 9), (fx + 8, fy, zf + 9), 3.6), cyl((fx + 41, fy, zf + 9), (fx + 49, fy, zf + 9), 3.6))
    # ── pot ──
    g = 'Dimmer pot'
    X, Z, yp = P.POT_X, P.POT_Z, P.YP
    add('pot', g, 'pot 25 dia', '#8d939b', cyl((X, yp, Z), (X, yp + P.POT_T, Z), P.POT_D / 2, 48), cyl((X, yp - 10, Z), (X, yp, Z), 4.32), cyl((X, yp - 20, Z), (X, yp - 10, Z), 2.9),
        cyl((X + P.POT_NUB_R, yp - 1.6, Z), (X + P.POT_NUB_R, yp, Z), 1.25), *[block(X + a - 1.5, X + a + 1.5, yp + 3, yp + 4, Z + 11, Z + 20) for a in (-5, 0, 5)])
    add('knob', g, 'knob (est. 30 dia)', '#1a1a1a', cyl((X, yp - 27, Z), (X, yp - 8, Z), 12), cyl((X, yp - 8, Z), (X, yp - 5.5, Z), 15), op=.8)
    # ── 12 AWG and the cable to the light ──
    g = 'Main wires'
    w = zf + P.WIRE_Z
    add('w_red', g, '12 AWG red to fuse', '#d62728', tube([(P.RED_X, ya, w), (P.RED_X, 104, w), (P.RED_X, 113, w), (P.RED_X - 4, 122, w + 1), (P.RED_X - 13, 131, w + 2), (P.RED_X - 8, 138.5, w + 3), (fx + 2, fy, zf + 9)], 2.2))
    add('w_red2', g, 'red, fuse to cutoff IN', '#d62728', tube([(fx + 48, fy, zf + 9), (72, fy, zf + 10), (84, 133, 33), (104, 126, 41), (126, 112, 44), (131, 95, 44), (cx + 21, cy + 20.5, t + 4)], 1.9))
    add('w_blk', g, '12 AWG black to cutoff IN', '#111111', tube([(P.BLK_X, ya, w), (P.BLK_X, 116, w), (P.BLK_X + 4, 123.5, w - 1.5), (57, 126.3, w - 1.5), (70, 127, w), (82, 127.6, w + 8), (100, 126, 38), (122, 118, 42), (131, 102, 44), (cx + 21, cy + 15.5, t + 4)], 2.0))
    add('w_light', g, 'cable to the light', '#444444', tube([(128, P.EXIT_Y - 1, P.EXIT_Z), (P.X1, P.EXIT_Y, P.EXIT_Z), (P.X1 + 9, P.EXIT_Y + 3, P.EXIT_Z), (P.X1 + 14, P.EXIT_Y + 18, P.EXIT_Z), (P.X1 + 14, P.EXIT_Y + 40, P.EXIT_Z)], 3.8), op=.7)
    # ── screws and nuts at their real lengths ──
    g = 'Screws + nuts'

    def screw(c, z_head, L):
        return [cyl((*c, z_head), (*c, z_head + 2.6), 2.75, 20), cyl((*c, z_head - L), (*c, z_head), 1.5, 14)]

    def nut(c, z_top):
        return [block(c[0] - 2.65, c[0] + 2.65, c[1] - 2.65, c[1] + 2.65, z_top - 2.2, z_top)]
    steel, S = '#b8bec6', []
    for c in P.JOINTS:
        S += screw(c, zf - 1.0, 6) + nut(c, 2.8)
    add('hw_joint', g, 'joint: 4 x M3x6', steel, *S); S = []
    for c in P.COV_HOLES:
        S += screw(c, P.ZW + P.COVER_T, 10) + nut(c, P.ZW - 2.2)
    for c in P.BAY_HOLES:
        S += screw(c, P.ZB + P.COVER_T, 10) + nut(c, P.ZB - 2.0)
    add('hw_covers', g, 'covers: 6 x M3x10', steel, *S)
    a, b = P.FR_BOSS
    add('hw_frame', g, 'frame: 2 x M3x10 (one through the bracket)', steel, *screw(a, P.ZD + 3 - P.LOSS, 10), *nut(a, P.ZD - 1.6), *screw(b, P.ZD + 5, 10), *nut(b, P.ZD - 1.6)); S = []
    for c in P.CO_HOLES:
        S += screw(c, t, 6) + nut(c, P.ZD + 6 - P.LOSS - P.ROOF)
    add('hw_cutoff', g, 'cutoff: 4 x M3x6', steel, *S); S = []
    for c in P.BK_HOLES:
        S += [cyl((c[0], by + 1.6, c[1]), (c[0], by + 4.2, c[1]), 2.75, 20), cyl((c[0], by - 4.4, c[1]), (c[0], by + 1.6, c[1]), 1.5, 14),
              block(c[0] - 2.65, c[0] + 2.65, P.CAR_Y0 + 3.8 - P.ROOF, P.CAR_Y0 + 6 - P.ROOF, c[1] - 2.65, c[1] + 2.65)]
    add('hw_buck', g, 'buck: 2 x M3x6', steel, *S)
    return p


def printed(names, h=0.4):
    """Meshes of printed parts, for showing them as overlays on another part's voxels."""
    from scipy import ndimage
    from skimage import measure
    look = dict(frame=('clamp frame', '#58d68d', .8), carrier=('buck bracket', '#82e0aa', .8), cover=('main cover (clear)', '#aee3ff', .25),
                bay_cover=('wire bay cover (clear)', '#aee3ff', .25), box=('box', '#8899aa', .3), tray=('tray', '#8899aa', .3))
    out = {}
    for n in names:
        fn, b = P.PARTS[n]
        lo = np.array(b[::2]) - 1.03; k = np.ceil((np.array(b[1::2]) + 1 - lo) / h).astype(int)
        x = (lo[0] + (np.arange(k[0]) + .5) * h)[None, :]; y = (lo[1] + (np.arange(k[1]) + .5) * h)[:, None]
        v = np.stack([np.broadcast_to(fn(x, y, float(lo[2] + (i + .5) * h)), (k[1], k[0])) for i in range(k[2])]).astype(np.float32)
        vt, fc, _, _ = measure.marching_cubes(ndimage.gaussian_filter(v, .5), .5, spacing=(h,) * 3)
        out['asm_' + n] = ('Printed parts', look[n][0], look[n][1], look[n][2], (vt[:, ::-1] + lo + h / 2)[fc[:, ::-1]])
    return out


def _write(path, tris):
    tris = np.asarray(tris, np.float32)
    rec = np.zeros(len(tris), np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]))
    rec['v'] = tris
    path.write_bytes(b'light_power_box'.ljust(80, b' ') + struct.pack('<I', len(tris)) + rec.tobytes())


def overlays(tag, dx, dy, dz, with_printed=()):
    DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (group, label, color, op, t) in {**build(), **printed(with_printed)}.items():
        path = DIR / f'{tag}_{name}.stl'
        _write(path, t[..., [1, 2, 0]] + np.array([dx, dy, dz]))     # cyclic: a proper rotation, windings kept
        out.append(dict(file=path.relative_to(ROOT).as_posix(), color=color, opacity=op, label=label, group=group))
    return out


def plate_overlays(name, trim, with_printed=()):
    """Overlays in the frame of light_power_box_plates.piece(name, -length / 2)."""
    x0, x1, y0, y1, z0, _ = P.PARTS[name][1]
    return overlays(name, -(y1 - y0) / 2 - y0, -z0 - trim, -(x1 - x0) / 2 - x0, with_printed)
