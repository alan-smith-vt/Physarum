"""Check a supported design: floating spots, true 3D gap from branches to part, unsupported reach, support volume, peak layer.
    python trees_check.py light_power_box_stand        the design needs SEGS (from trees.plan) and MODEL (.mono / .BOUNDS or PART, BOUNDS)
"""
import importlib, sys
import numpy as np
from scipy import ndimage
import trees

D = importlib.import_module('designs.' + sys.argv[1]); S, part, b = D.SEGS, D.PART, D.BOUNDS
h = .25; P = trees.PAD
x = np.arange(b[0] - P + .02, b[1] + P, h)[None, :]; z = np.arange(b[4] - P + .02, b[5] + P, h)[:, None]; ys = np.arange(b[2] + h / 2, b[3], h)
v = np.zeros((len(ys), z.size, x.size), bool); prev = None; isl = []; ml = 0; area = []; hang = (0, 0)
for i, y in enumerate(ys):
    v[i] = part(x, float(y), z); s = trees.stamp(np.zeros(v.shape[1:], bool), x, float(y), z, S); u = v[i] | s
    ml += (s & ~v[i]).sum() * h ** 3 / 1000; area.append(u.sum() * h * h)
    if prev is not None:
        lab, n = ndimage.label(u, np.ones((3, 3))); ok = set(np.unique(lab[prev & u]).tolist())
        for k in set(range(1, n + 1)) - ok:
            q = np.argwhere(lab == k).mean(0); isl.append((round(float(x[0, int(q[1])]), 1), round(float(y), 1), round(float(z[int(q[0]), 0]), 1)))
        new = v[i] & ~ndimage.binary_dilation(prev, np.ones((3, 3)))
        if new.any():
            hang = max(hang, (round(float((ndimage.distance_transform_edt(~(prev | (u & ndimage.binary_dilation(prev)))) * h)[new].max()), 1), round(float(y), 1)))
    prev = u
d = ndimage.distance_transform_edt(~v) * h; tips = S[(S[:, 6] < .26) | (S[:, 7] < .26)]; tips = np.concatenate([tips[:, :3], tips[:, 3:6]])
c = (S[:, :3] + S[:, 3:6]) / 2; r = (S[:, 6] + S[:, 7]) / 2; far = np.min(np.linalg.norm(c[:, None] - tips[None], axis=2), axis=1) > 6
g = d[((c[:, 1] - b[2]) / h).astype(int).clip(0, len(ys) - 1), ((c[:, 2] - z[0, 0]) / h).astype(int).clip(0, z.size - 1), ((c[:, 0] - x[0, 0]) / h).astype(int).clip(0, x.size - 1)] - r
dr = np.abs(S[:, 6] - S[:, 7]) / np.maximum(np.abs(S[:, 1] - S[:, 4]), .05); j = (np.minimum(S[:, 6], S[:, 7]) >= .49) & (S[:, 4] > b[2] + 2.5)
print(f'steepest width change along a branch: {dr[j].max():.2f} mm per mm (a collar shows as > 0.3)')
print(f'floating spots: {len(isl)}', isl[:8]); print(f'smallest gap branch to part (not within 6 mm of a tip): {g[far].min():.2f} mm')
print(f'largest unsupported reach: {hang[0]} mm at y {hang[1]}'); print(f'supports {ml:.0f} ml; peak layer {max(area):.0f} mm2 at {ys[int(np.argmax(area))] - b[2]:.1f} mm up')
