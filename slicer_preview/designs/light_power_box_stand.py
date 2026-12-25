"""Plate: the one-piece light power box (light_power_box_mono) standing on its pot face, with Cura-style tree supports (trees.py).
Smoky black + Tenacious 75/25.   python generate.py light_power_box_stand   -> viewer /powerstand  (supports = 2nd piece)"""
from pathlib import Path
import numpy as np
import trees
from geometry import implicit_piece
from designs import light_power_box_mono as M

SUPPORTS = False
EXPOSURE_S, BOTTOM_EXPOSURE_S = M.EXPOSURE_S, M.BOTTOM_EXPOSURE_S
EF_H, EF_IN, PAD = 0.8, 0.45, trees.PAD            # elephant's foot as on the other plates; room for trunks beside the part
X0, X1, Y0, Y1, Z0, Z1 = M.BOUNDS
_CACHE = Path(__file__).resolve().parents[1] / 'out' / 'light_power_box_stand_trees.npz'


def _segs():
    src = sum(Path(f).stat().st_mtime for f in (M.__file__, M.P.__file__, trees.__file__))
    if _CACHE.exists() and float(np.load(_CACHE)['src']) == src:
        return np.load(_CACHE)['segs']
    s = trees.plan(M.mono, M.BOUNDS, block=M.block)['segs']
    np.savez(_CACHE, segs=s, src=src)
    return s


SEGS, PART, BOUNDS = _segs(), M.mono, M.BOUNDS        # for trees_check.py


def box(px, h, pz):
    e, x, y, z = EF_IN * (EF_H - h) / EF_H, px + X0, h + Y0, pz + Z0
    if e <= 0:
        return M.mono(x, y, z)
    return M.mono(x - e, y, z - e) & M.mono(x + e, y, z - e) & M.mono(x - e, y, z + e) & M.mono(x + e, y, z + e)


def supports(px, h, pz):
    x, z = px + X0 - PAD, pz + Z0 - PAD
    return trees.stamp((x < -1e9) & (z < 0), x, h + Y0, z, SEGS)


CX, CZ = (X0 + X1) / 2, (Z0 + Z1) / 2
PIECES = [implicit_piece(X1 - X0, Y1 - Y0, Z1 - Z0, box, x0=X0 - CX, z0=Z0 - CZ),
          implicit_piece(X1 - X0 + 2 * PAD, Y1 - Y0, Z1 - Z0 + 2 * PAD, supports, x0=X0 - PAD - CX, z0=Z0 - PAD - CZ)]


def __getattr__(name):                       # viewer only
    if name != 'OVERLAYS':
        raise AttributeError(name)
    from designs import light_power_box_parts as Q
    Q.DIR.mkdir(parents=True, exist_ok=True)
    trees_ = np.concatenate([Q.cyl(a[:3], a[3:6], a[6], 10, a[7]) for a in SEGS if np.linalg.norm(a[:3] - a[3:6]) > 1e-4])
    p = {'supports': ('Tree supports', 'branches', '#ff6a13', 1.0, trees_), **Q.build(), **Q.printed(('frame', 'carrier', 'cover', 'bay_cover'))}
    p.pop('hw_joint')
    out = []
    for n, (group, label, color, op, t) in p.items():
        f = Q.DIR / f'stand_{n}.stl'
        Q._write(f, t - np.array([CX, Y0, CZ]))                  # print frame = assembly frame, only moved
        out.append(dict(file=f.relative_to(Q.ROOT).as_posix(), color=color, opacity=op, label=label, group=group))
    return out
