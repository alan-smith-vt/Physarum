"""Labels the straight-down renders of light_power_box (top_box / top_frame .png) -> top_labelled.png."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from designs import light_power_box as P                         # noqa: E402
OUT = ROOT / 'out' / 'light_power_box'
hh, hw, cx, cy = 90, 90 * 1000 / 1150, 68, 69                    # render: ortho 180 over the 1150 px side
fig, ax = plt.subplots(1, 2, figsize=(17, 9.6))
for a, v, t in zip(ax, ('top_box', 'top_frame'), ('Box, empty', 'Clamp frame and buck bracket in place')):
    a.imshow(plt.imread(OUT / f'{v}.png'), extent=(cx - hw, cx + hw, cy - hh, cy + hh))
    a.set_title(t, fontsize=14); a.axis('off'); a.set_xlim(2, 182); a.set_ylim(-20, 158)


def lab(a, p, q, t, c='#d62728', ring=6):
    a.annotate(t, p, q, fontsize=10.5, color=c, va='center', ha='left' if q[0] > p[0] else 'right',
               arrowprops=dict(arrowstyle='-|>', color=c, lw=1.8, shrinkB=0 if not ring else 10))
    if ring:
        a.add_patch(plt.Circle(p, ring, fill=False, ec=c, lw=2.2))


b0, b1 = P.FR_BOSS
for a in ax:
    lab(a, b0, (146, b0[1]), 'frame screw' if a is ax[1] else 'post for the\nframe screw')
    lab(a, b1, (146, b1[1]), 'frame screw' if a is ax[1] else 'post for the\nframe screw')
g = '#1a6fb5'
lab(ax[0], (P.CAR_X1, P.CAR_Y0 + 1.5), (146, 122), 'grooves for the\nbuck bracket', g, 0)
lab(ax[0], (P.FUX + 30, P.FUY - 1.3), (146, 136), 'fuse rib', g, 0)
lab(ax[0], (P.CX + 8, P.DY - 1.4), (146, 2), 'driver rail', '#2a8f3c', 0)
lab(ax[0], (P.CX + 8, P.DY + P.DR_L + 1.4), (146, 92), 'driver rail\n(new)', '#2a8f3c', 0)
lab(ax[0], (P.DX - 1.4, P.CY), (56, 62), 'driver\nstop', g, 0)
lab(ax[0], P.COV_HOLES[3], (146, 148), 'cover screw\n(4 corners)', g, 0)
lab(ax[0], (P.POT_X, P.YP), (146, -14), 'pot shaft hole', g, 0)
lab(ax[1], (P.FR_X0 + 3, P.CY), (56, 62), 'this edge wedges\nunder the\nsloped wall', '#d62728', 0)
lab(ax[1], P.CO_HOLES[3], (146, 82), 'cutoff screws\n(4)', g, 0)
lab(ax[1], (P.CAR_X1 - 3, P.CAR_Y0 + 3), (146, 122), 'buck bracket', g, 0)
fig.tight_layout(); fig.savefig(OUT / 'top_labelled.png', dpi=100)
