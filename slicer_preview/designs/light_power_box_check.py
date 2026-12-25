"""Collisions, connectivity and plate fit of light_power_box v1; writes meshes to out/light_power_box/*.ply.
    python -m designs.light_power_box_check      (from slicer_preview/)
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage import measure
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from designs import light_power_box as P                         # noqa: E402
from designs.pi_box_export import write_ply                      # noqa: E402

H = 0.4
# odd offsets: no sample may land exactly on a design plane, or touching faces count as overlaps
LO, HI = np.array([-14.07, -56.07, -2.07]), np.array([142., 153., 64.])
N = np.ceil((HI - LO) / H).astype(int)
X = (LO[0] + (np.arange(N[0]) + .5) * H)[None, :]
Y = (LO[1] + (np.arange(N[1]) + .5) * H)[:, None]
Z = LO[2] + (np.arange(N[2]) + .5) * H


def vol(fn):
    return np.stack([np.broadcast_to(fn(X, Y, float(z)), (N[1], N[0])) for z in Z])


def block(x0, x1, y0, y1, z0, z1):
    return lambda x, y, z: P.rect(x, y, x0, x1, y0, y1) & (z0 <= z <= z1)


zc = P.ZD + P.FR_T + P.FR_SO - P.LOSS
by = P.CAR_Y0 + P.CAR_T + 3
COMP = dict(
    adapter=block(0, P.AD_W, 0, P.AD_L, P.ZF, P.ZF + P.AD_H),
    battery=block(P.AD_W / 2 - 43.18, P.PACK_X, -52, P.AD_L + 13, P.ZF + P.PACK_Z, 64),
    latch=block(P.AD_W / 2 - 36.5, P.AD_W / 2 + 36.5, -52, -0.1, P.ZF + 8, P.ZF + P.PACK_Z - 0.1),   # flare, worst case 6
    driver=block(P.DX, P.DX + P.DR_W, P.DY, P.DY + P.DR_L, P.ZF, P.ZD),
    cutoff=block(P.CC - 21, P.CC + 21, P.CCY - 28.5, P.CCY + 28.5, zc, zc + P.CO_H),
    buck=block(P.BKX - 22.5, P.BKX + 22.5, by, by + P.BK_H, P.BKZ - 10.5, P.BKZ + 10.5),
    # solder under the four corner pads (1.0 below the board as measured by the user: 2 mm left of the 3) + 2 mm of wire stub
    buck_solder=lambda x, y, z: (abs(abs(x - P.BKX) - 21.0) <= 3.5) & (abs(abs(z - P.BKZ) - 8.7) <= 2.0) & (y >= by - 1.0) & (y <= by + 3.0),
    buck_wire=block(P.BKX + 22.5, P.X1 - P.W - 0.5, by - 0.6, by + 2.2, P.BKZ - 10.5, P.BKZ - 6.0),      # lower right pair, out past the post
    fuse=block(P.FUX + 8, P.FUX + 42, P.FUY, P.FUY + P.FU_T, P.ZF, P.ZF + P.FU_H),
    pot=lambda x, y, z: (y >= P.YP) & (y <= P.YP + P.POT_T) & ((x - P.POT_X) ** 2 + (z - P.POT_Z) ** 2 <= 12.5 ** 2),
    wires=lambda x, y, z: np.logical_or.reduce([P.circ(x, y, c, 4.0) for c in P.DR_WIRES]) & (P.ZD < z < P.ZD + 6))

OUT = Path(__file__).resolve().parents[1] / 'out' / 'light_power_box'


def one(kind_name):
    """Volume (bit-packed) of one part or component; for a part also its mesh and overhang report."""
    kind, k = kind_name
    v = vol(P.PARTS[k][0] if kind == 'part' else COMP[k])
    msg = []
    if kind == 'part':
        n = ndimage.label(v)[1]
        (a, b, c, e, f, g) = P.PARTS[k][1]
        msg.append(f'{k}: {n} body, {v.sum() * H ** 3 / 1000:.0f} ml, {b - a:.1f} x {e - c:.1f} x {g - f:.1f}')
        if k in ('box', 'tray'):                                 # solid with nothing within 45 deg below
            sup = np.zeros_like(v); sup[1:] = ndimage.binary_dilation(v[:-1], np.ones((1, 3, 3), bool))
            o = v & ~sup; o[:int(np.argmax(v.any((1, 2)))) + 1] = False
            lab, _ = ndimage.label(o)
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                if (lab[sl] == i).sum() * H * H > 6:
                    c0 = [LO[2 - q] + (sl[q].start + sl[q].stop) / 2 * H for q in range(3)]
                    ext = [(sl[q].stop - sl[q].start) * H for q in (2, 1)]
                    msg.append(f'   overhang at x {c0[2]:.0f} y {c0[1]:.0f} z {c0[0]:.1f}: {ext[0]:.1f} x {ext[1]:.1f}')
        g = ndimage.gaussian_filter(np.pad(v.astype(np.float32), 1), 0.6)
        vt, fc, _, _ = measure.marching_cubes(g, 0.5, spacing=(H,) * 3)
        OUT.mkdir(parents=True, exist_ok=True)
        write_ply(OUT / f'{k}.ply', np.stack([vt[:, 2], vt[:, 1], vt[:, 0]], 1) - H / 2 + LO, fc)
    return k, np.packbits(v), msg


if __name__ == '__main__':
    jobs = [('part', k) for k in P.PARTS] + [('comp', k) for k in COMP]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs))
    allv = {k: b for k, b, _ in res}
    bad = 0
    for a, b in itertools.combinations(allv, 2):
        n = int(np.unpackbits(allv[a] & allv[b]).sum())
        if n:
            bad += 1; print(f'OVERLAP {a} / {b}: {n * H ** 3:.1f} mm3')
    print('overlaps:', bad)
    # screw holes line up: every cover / frame / ear hole axis is open through the part and through its post's top
    def open_at(fn, c, z):
        return not bool(fn(np.array([[c[0]]]), np.array([[c[1]]]), z).any())
    for nm, top, zt, post, zp, holes in (('cover', P.cover, P.ZW + 1, P.box, P.ZW - 1, P.COV_HOLES),
                                         ('bay cover', P.bay_cover, P.ZB + 1, P.tray, P.ZB - 1, P.BAY_HOLES),
                                         ('frame', P.frame, P.ZD + 1, P.box, P.ZD - 1, P.FR_BOSS),
                                         ('bracket ear', P.carrier, P.ZD + 4, P.frame, P.ZD + 1, P.FR_BOSS[1:])):
        print(f'{nm} holes on their posts:', [open_at(top, c, zt) and open_at(post, c, zp) for c in holes])
    for nm, k, z, body, zb in (('cover / box', 'cover', P.ZW + 1, P.box, P.ZW - .5), ('bay cover / tray', 'bay_cover', P.ZB + 1, P.tray, P.ZB - .5)):
        a, b = (np.argwhere(np.broadcast_to(f(X, Y, q), (N[1], N[0]))) for f, q in ((P.PARTS[k][0], z), (body, zb)))
        print(f'{nm} outline mismatch (mm, y0 x0 y1 x1):', np.round((np.r_[a.min(0), a.max(0)] - np.r_[b.min(0), b.max(0)]) * H, 1))
    un = lambda k: np.unpackbits(allv[k], count=int(np.prod(N))).reshape(N[::-1]).astype(bool)
    d = ndimage.distance_transform_edt(~un('box')) * H
    print('to box: ' + ', '.join(f'{k} {d[un(k)].min():.1f}' for k in COMP))
    for _, _, m in res:
        print(*m, sep='\n', end='\n' if m else '')
