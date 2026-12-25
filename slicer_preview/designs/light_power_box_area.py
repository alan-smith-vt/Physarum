"""Layer area up the box from the model (0.2 mm grid); the .goo is the final word.  python designs/light_power_box_area.py"""
import sys; sys.path.insert(0, '.')      # run from slicer_preview/
import numpy as np
from designs import light_power_box as P
h = .2; X = np.arange(P.FLX, P.X1, h)[None, :] + .07; Y = np.arange(P.Y0, P.Y1, h)[:, None] + .07
zs = [*np.arange(.1, 8, .25), 9, 10, 12, 15, 25, 40, 52, 55]          # fine through the floor: a coarse list missed the peak
a = [np.broadcast_to(P.box(X, Y, z), (Y.size, X.size)).sum() * h * h for z in zs]
fl = [np.broadcast_to(P.box(X, Y, z), (Y.size, X.size))[:, X[0] < P.X0].sum() * h * h for z in zs]
for z, v, f in zip(zs, a, fl): print(f'z {z:5.2f}: {v:7.0f} mm2   (under the adapter {f:5.0f})')
print(f'peak {max(a):.0f} at z {zs[int(np.argmax(a))]:.1f}')
