"""Concept sketch (for approval, not a model): combined lattice coupon plate, 2026-10-26.

Left block: the flood-fill gyroid support coupon v2 as already planned (designs/tpms_coupon_v2.py, unchanged):
4 x 4 cells (rows: fine-lattice period x sheet t, columns: air gap) + the pocket cell.
Right block (new): bumper-lattice cells for squash / drop tests: 4 sheet thicknesses x 3 periods, uniform gyroid,
20 x 20 x 12 on a 0.6 foot with a 1 mm solid top plate. Open sides so it drains and washes (ultrasound).
Plate A: the whole layout in the usual fast/Tenacious blend. Plate B (optional): the bumper block alone in pure
Tenacious, to see how thin it will go and how it bends compared with the blend.

    python lattice_coupon_sketch.py -> lattice_coupon_sketch.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Circle

PLATE_X, PLATE_Y = 211.68, 118.37          # Saturn 4 Ultra 16K build area (approx.)
# support coupon v2 (from tpms_coupon_v2.py)
S_PITCH, S_CELL, S_CAP = 20.0, 16.0, 14.0
S_GAPS = [0.0, 0.05, 0.10, 0.15]
S_LATT = [(1.5, 0.30), (1.5, 0.60), (2.5, 0.30), (2.5, 0.60)]
# bumper cells (new)
B_T = [0.3, 0.4, 0.5, 0.7]                 # sheet thickness, columns
B_P = [3.0, 4.0, 5.0]                      # gyroid period, rows
B_CELL, B_PITCH, B_H, B_TOP, B_FOOT = 20.0, 24.0, 12.0, 1.0, 0.6

S_X0, S_Y0 = 6.0, 12.0
B_X0 = S_X0 + 5 * S_PITCH + 8.0
B_Y0 = 12.0

fig = plt.figure(figsize=(18, 10.5))

# ── plate layout, top view ──
ax = fig.add_axes([0.03, 0.36, 0.62, 0.56]); ax.set_aspect('equal')
ax.set_title('Plate A, top view (mm). Plate outline approx. 211 x 118', fontsize=12)
ax.add_patch(Rectangle((0, 0), PLATE_X, PLATE_Y, fc='#f7f7f7', ec='k', lw=1.5))
for r, (lp, lt) in enumerate(S_LATT):
    for c, g in enumerate(S_GAPS):
        x, y = S_X0 + c * S_PITCH, S_Y0 + r * S_PITCH
        ax.add_patch(Rectangle((x, y), S_CELL, S_CELL, fc='#d5e3f0', ec='#36c'))
        ax.add_patch(Rectangle((x + 1, y + 1), S_CAP, S_CAP, fc='none', ec='#36c', ls=':'))
    ax.text(S_X0 - 1, S_Y0 + r * S_PITCH + 8, f'{lp}/{lt}', ha='right', va='center', fontsize=8, color='#36c')
for c, g in enumerate(S_GAPS):
    ax.text(S_X0 + c * S_PITCH + 8, S_Y0 - 3, f'gap {g}', ha='center', fontsize=8, color='#36c')
px = S_X0 + 4 * S_PITCH
ax.add_patch(Rectangle((px, S_Y0), S_CELL, S_CELL * 1.2, fc='#c9dcef', ec='#36c', hatch='//'))
ax.text(px + 8, S_Y0 + 22, 'pocket\ncell', ha='center', fontsize=8, color='#36c')
ax.text(S_X0, S_Y0 + 4 * S_PITCH + 2, 'Support coupon v2 (as planned, unchanged)\nrows: fine period / sheet t, cols: air gap',
        fontsize=9, color='#36c')

for r, p in enumerate(B_P):
    for c, t in enumerate(B_T):
        x, y = B_X0 + c * B_PITCH, B_Y0 + r * B_PITCH
        ax.add_patch(Rectangle((x, y), B_CELL, B_CELL, fc='#f5cba7', ec='#c0392b'))
        xs = np.linspace(x + 1, x + B_CELL - 1, 60)
        for k in range(int(B_CELL / p) + 1):
            ax.plot(xs, y + 1 + (k + 0.5) * p * 0.98 + 0.25 * p * np.sin(2 * np.pi * (xs - x) / p), color='#c0392b',
                    lw=0.4 + 2.2 * t)
            if y + 1 + (k + 1) * p > y + B_CELL: break
    ax.text(B_X0 - 1, B_Y0 + r * B_PITCH + 10, f'P {p}', ha='right', va='center', fontsize=8, color='#c0392b')
for c, t in enumerate(B_T):
    ax.text(B_X0 + c * B_PITCH + 10, B_Y0 - 3, f't {t}', ha='center', fontsize=8, color='#c0392b')
ax.text(B_X0, B_Y0 + 3 * B_PITCH + 2, 'Bumper cells (new): 20 x 20 x 12\ncols: sheet t, rows: period', fontsize=9, color='#c0392b')
ax.set_xlim(-6, PLATE_X + 4); ax.set_ylim(-8, PLATE_Y + 4)

# ── bumper cell section ──
bx = fig.add_axes([0.68, 0.52, 0.30, 0.40]); bx.set_aspect('equal')
bx.set_title('Bumper cell, section (X across, Z up)', fontsize=12)
bx.add_patch(Rectangle((0, 0), B_CELL, B_FOOT, fc='#888', ec='k'))
bx.add_patch(Rectangle((0, B_H - B_TOP), B_CELL, B_TOP, fc='#888', ec='k'))
zz = np.linspace(B_FOOT, B_H - B_TOP, 200)
for k in np.arange(0, B_CELL + 0.1, 4.0):
    bx.plot(k + 1.0 * np.sin(2 * np.pi * zz / 4.0), zz, color='#c0392b', lw=1.5)
bx.annotate('', (B_CELL + 2, 0), (B_CELL + 2, B_H), arrowprops=dict(arrowstyle='<->'))
bx.text(B_CELL + 3, B_H / 2, '12', va='center')
bx.text(B_CELL / 2, B_H + 0.6, '1 mm solid top (load plate)', ha='center', fontsize=8)
bx.text(B_CELL / 2, -1.6, '0.6 foot (adhesion), sides open to drain', ha='center', fontsize=8)
bx.text(1, B_H / 2, 'uniform\ngyroid', fontsize=8, color='#c0392b', bbox=dict(fc='w', ec='none', alpha=0.8))
bx.set_xlim(-2, B_CELL + 6); bx.set_ylim(-3, B_H + 2.5)

fig.text(0.68, 0.46, 'Combined lattice coupon', fontsize=15, weight='bold')
fig.text(0.68, 0.06, '\n'.join([
    'Support block (blue), from tpms_coupon_v2.py:',
    ' - pull each cap with a peak-hold scale -> N / 196 mm2',
    ' - feel / photo the cap underside, time the cleanup',
    '',
    'Bumper block (red), new:',
    ' - squash: load at 25 % and 50 % strain (kitchen scale',
    '   + press), springback after 1 min',
    ' - drop: fixed weight, fixed height onto each cell;',
    '   note bottoming out, cracks, permanent set',
    ' - pick the cell that just does not bottom out',
    '   -> sets the bumper cap lattice',
    '',
    'Plate A: whole layout, usual fast/Tenacious blend',
    'Plate B (optional): bumper block only, pure Tenacious',
    'Bonus: squash the support blocks\' sparse middles',
    '(t ~0.35) after the caps are pulled off',
]), fontsize=10, va='bottom', family='monospace')

fig.text(0.03, 0.30, 'Open questions', fontsize=12, weight='bold')
fig.text(0.03, 0.08, '\n'.join([
    '1. Bumper grid: 4 t x 3 P = 12 cells. Add a 0.2 column (sacrificial lower limit)?',
    '2. Drop rig: weight and height to standardise on (e.g. 500 g from 300 mm onto the top plate)?',
    '3. Plate B in pure Tenacious worth a vat swap, or skip?',
    '4. Height 12 mm matches the planned bumper; also a 6 mm set to compare Sorbothane-dome travel?',
]), fontsize=10, va='bottom')

out = Path(__file__).with_suffix('.png')
fig.savefig(out, dpi=110)
print(out)
