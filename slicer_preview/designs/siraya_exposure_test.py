"""Exposure ladder from Siraya Tech's public V5 test model (2026-12-20, user: "theirs is just miles better").

Six copies of the unmodified STL (siraya.tech/pages/siraya-tech-test-model -> Google Drive; local copy
out/ref_siraya/siraya_test_v5.stl, not in git), each at a different dose by pixel gray, with one letter engraved
in the model's reserved ID area (bottom left: STL x -18..-8, y -20..-14), 0.6 mm into its 1.6 mm base top.
A = 100 % ... F = 50 % of EXPOSURE_S.

Siraya's note: printing only the first 3.5 mm is enough for a quick iteration; QUICK_H = 3.5 does that.

Orientation: STL z up -> build up, STL y -> -plate z (a rotation, not a mirror: text reads correctly from above).
"""
from pathlib import Path
import struct
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from stl_slicer import stl_piece
from printer import PX_MM, PZ_MM, LY_MM

SUPPORTS = False
EXPOSURE_S = 2.5
BOTTOM_EXPOSURE_S = 15.0

STL = Path(__file__).resolve().parents[1] / 'out' / 'ref_siraya' / 'siraya_test_v5.stl'
DOSE = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
LETTERS = 'ABCDEF'
N_COLS = 3
GAP = 3.0
QUICK_H = None                   # e.g. 3.5: only the first 3.5 mm (Siraya's quick-iteration tip)

ID_BOX = (-18.0, -8.0, -20.0, -14.0)     # STL x0, x1, y0, y1 (reserved ID area)
BASE_TOP, ENGRAVE = 1.6, 0.6


def _letter_mask(ch, xs, ys):
    """Bool image over STL (x, y) sample points: True inside the letter, fitted to ID_BOX, upright in STL y."""
    path = TextPath((0, 0), ch, size=10, prop=FontProperties(family='DejaVu Sans', weight='bold'))
    e = path.get_extents()
    x0, x1, y0, y1 = ID_BOX
    sc = 0.9 * min((x1 - x0) / e.width, (y1 - y0) / e.height)
    cx = (x0 + x1) / 2 - (e.x0 + e.width / 2) * sc
    cy = (y0 + y1) / 2 - (e.y0 + e.height / 2) * sc
    pts = np.stack([(xs - cx) / sc, (ys - cy) / sc], -1).reshape(-1, 2)
    return path.contains_points(pts).reshape(xs.shape)


SHELL_DIR = STL.parent / 'shells'


def _shell_files():
    """The STL is 92 overlapping closed shells (features sunk into the base). An even-odd slice of the whole mesh
    turns every overlap into a hole (sliced volume came out 18 % short), so each shell is sliced on its own and the
    images are OR'd. Each shell file also carries one degenerate triangle spanning the whole model's bounding box,
    so every shell slices on the same pixel grid."""
    files = sorted(SHELL_DIR.glob('shell_*.stl'))
    if files:
        return files
    d = STL.read_bytes(); n = int.from_bytes(d[80:84], 'little')
    a = np.frombuffer(d[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))
    v = a['v'].reshape(-1, 3).astype(np.float64)
    _, idx = np.unique(np.round(v * 1e4).astype(np.int64), axis=0, return_inverse=True)
    f = idx.reshape(-1, 3); nv = idx.max() + 1
    r = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]); c = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(nv, nv)), directed=False)
    lo, hi = v.min(0), v.max(0)
    span = np.zeros(1, a.dtype); span['v'] = np.concatenate([lo, hi, lo]).astype(np.float32)
    SHELL_DIR.mkdir(exist_ok=True)
    for k in np.unique(lab[f[:, 0]]):
        sub = np.concatenate([a[lab[f[:, 0]] == k], span])
        with open(SHELL_DIR / f'shell_{k:03d}.stl', 'wb') as o:
            o.write(b'siraya v5 shell'.ljust(80, b' ')); o.write(struct.pack('<I', len(sub))); o.write(sub.tobytes())
    return sorted(SHELL_DIR.glob('shell_*.stl'))


_UNION = {}


def _union_piece():
    """One shared union slicer for all copies (same geometry): the last layer's image is cached, and each shell is
    only sliced on the layers its own height range (STL z, without the bounding-box triangle) covers."""
    if 'p' not in _UNION:
        files = _shell_files()
        shells = [stl_piece(str(f), rot_x=-np.pi / 2) for f in files]
        ranges = []
        for f in files:
            d = f.read_bytes(); n = int.from_bytes(d[80:84], 'little')
            z = np.frombuffer(d[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('a', '<u2')]))['v'][:-1]
            z = z.reshape(-1, 3)[:, 2]
            ranges.append((int(z.min() / LY_MM) - 1, int(np.ceil(z.max() / LY_MM)) + 1))
        base = shells[0]
        cache = {}

        def make_slice(layer):
            if cache.get('layer') != layer:
                img = np.zeros((base['H'], base['W']), np.uint8)
                for q, (l0, l1) in zip(shells, ranges):
                    if l0 <= layer <= l1:
                        np.maximum(img, q['make_slice'](layer), out=img)
                cache['layer'], cache['img'] = layer, img
            return cache['img']
        _UNION['p'] = dict(base, make_slice=make_slice)
    return dict(_UNION['p'])


def copy_piece(dose, letter, x0, z0):
    p = _union_piece()
    xm, zm = p['OFFSET_X_MM'], p['OFFSET_Z_MM']          # mesh frame: plate z = -STL y
    W, H = p['W'], p['H']
    X = xm + (np.arange(W) + 0.5) * PX_MM
    Z = zm + (np.arange(H) + 0.5) * PZ_MM
    XX, ZZ = np.meshgrid(X, Z)
    mask = _letter_mask(letter, XX, -ZZ)                   # STL y = -plate z
    gray = np.uint8(round(255 * dose))
    orig = p['make_slice']

    def make_slice(layer, _o=orig):
        img = _o(layer)
        y = (layer + 0.5) * LY_MM
        if BASE_TOP - ENGRAVE <= y < BASE_TOP:
            img = np.where(mask, np.uint8(0), img)
        return np.where(img > 0, gray, np.uint8(0)).astype(np.uint8)

    p['make_slice'] = make_slice
    p['OFFSET_X_MM'], p['OFFSET_Z_MM'] = x0, z0
    if QUICK_H:
        p['N_SLICES'] = min(p['N_SLICES'], int(np.ceil(QUICK_H / LY_MM)))
    return p


def pieces(x0, z0):
    out = []
    w = 26.68 + 22.05; d = 11.45 + 22.95                   # STL footprint, x and y
    for i, (dose, ch) in enumerate(zip(DOSE, LETTERS)):
        r, c = divmod(i, N_COLS)
        out.append(copy_piece(dose, ch, x0 + c * (w + GAP), z0 + r * (d + GAP)))
    return out, (N_COLS * w + (N_COLS - 1) * GAP, 2 * d + GAP)


PIECES, SIZE = pieces(-(3 * 48.73 + 2 * GAP) / 2, -(2 * 34.4 + GAP) / 2)
