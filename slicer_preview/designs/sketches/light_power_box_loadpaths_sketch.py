"""Solid load paths vs gyroid of light_power_box, drawn from the model's own keep_box / keep_tray masks."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from designs import light_power_box as P                         # noqa: E402
h = .3
cm = ListedColormap(['#ffffff', '#f6c77d', '#2f6db3'])
xs, ys, zs = np.arange(-4, 141, h), np.arange(-14, 152, h), np.arange(0, P.ZW + 1, h)
fig = plt.figure(figsize=(17, 12)); gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], hspace=.3, wspace=.1)


def show(a, solid, full, ext, t, xl, yl):
    a.imshow(np.where(solid, 2, np.where(full, 1, 0)), origin='lower', extent=ext, cmap=cm, vmin=0, vmax=2, interpolation='nearest')
    a.set_title(t, fontsize=12); a.set_xlabel(xl); a.set_ylabel(yl)


def note(a, p, q, t):
    a.annotate(t, p, q, fontsize=9.5, ha='center', va='center', arrowprops=dict(arrowstyle='->', color='k'), bbox=dict(fc='w', ec='#999', pad=2))


a = fig.add_subplot(gs[:, 0]); X, Y = xs[None, :], ys[:, None]; z = P.FL + 1.5
bx = P.rect(X, Y, P.X0, P.X1, P.Y0, P.Y1); fl = P.rect(X, Y, P.FLX, P.X0, P.Y0, P.YB); tr = P.rect(X, Y, -P.W, P.X0, P.Y0, P.Y1) & ~fl
full = bx | fl | tr
show(a, (bx & P.keep_box(X, Y, z)) | fl | (tr & P.keep_tray(X, Y, z)), full, (xs[0], xs[-1], ys[0], ys[-1]), 'Floors, from above (tray left, box right)', 'x mm', 'y mm')
a.plot([P.X0] * 2, [P.Y0, P.YB], color='r', lw=3); a.set_ylim(-14, 175)
note(a, (P.X0, 55), (45, 162), 'your snap line: solid\nribs + 12 mm band')
note(a, (110, P.M4_Y), (118, 162), 'cross ribs carry on from the joint\nto the far wall')
note(a, P.AD_HOLES[0], (12, 168), 'adapter M4 pad')
for c, k in ((P.AD_HOLES, 'r'), (P.JOINTS, 'k'), (P.FR_BOSS, 'lime')):
    a.plot(*zip(*c), 'o', color=k, ms=7, mec='w')
a.text(68, -13.2, 'red: adapter M4   black: joint M3   green: clamp frame posts', ha='center', va='top', fontsize=9.5)
a.set_ylim(-22, 175)


def wall(fn, u, name, slot, lab):
    s = np.array([np.broadcast_to(fn(float(q)), u.shape) for q in zs])
    ax = fig.add_subplot(slot); show(ax, s, np.ones_like(s), (u[0], u[-1], zs[0], zs[-1]), name, lab, 'z mm'); return ax


one = lambda v: np.array([[v]])
yb = np.arange(P.Y0, P.Y1, h)
b = wall(lambda q: P.keep_box(one(P.X0 + 1), yb[:, None], q).ravel(), yb, 'Battery-side wall (with the 45° slope)', gs[0, 1], 'y mm: pot end <-> fuse end')
b.text(P.CY, P.ZD + 1.5, 'clamp frame wedges here', color='w', ha='center', va='center', fontsize=9.5)
c = wall(lambda q: P.keep_box(one(P.X1 - 1), yb[:, None], q).ravel(), yb, 'Outer (right) wall', gs[1, 1], 'y mm: pot end <-> fuse end')
c.text(P.EXIT_Y, P.EXIT_Z, 'cable\nexit', color='w', ha='center', va='center', fontsize=9.5); c.text(P.POST0, 20, 'post', color='w', ha='center', fontsize=9.5); c.text(P.POST1, 20, 'post', color='w', ha='center', fontsize=9.5)
xb = np.arange(P.STEP, P.X1, h)
g2 = gs[2, 1].subgridspec(1, 2, wspace=.25)
d = wall(lambda q: P.keep_box(xb[None, :], one(P.Y0 + 1), q).ravel(), xb, 'Pot-end wall', g2[0], 'x mm'); d.text(P.POT_X, P.POT_Z, 'pot', color='w', ha='center', va='center')
wall(lambda q: P.keep_box(xb[None, :], one(P.Y1 - 1), q).ravel(), xb, 'Fuse-end wall', g2[1], 'x mm')
fig.suptitle('Load paths: blue = solid, tan = gyroid', fontsize=16, y=.95)
fig.savefig(Path(__file__).with_name('light_power_box_loadpaths_sketch.png'), dpi=75, bbox_inches='tight')
