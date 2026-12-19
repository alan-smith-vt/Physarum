"""Sketch (for review, no numbers yet): 3 carry angles x 3 sites for scoring the light, 2026-12-19.

Carry angles (lamp axis = stick axis): vertical, 45 deg forward, horizontal (pointing the walking direction).
Sites:
  tunnel   the existing scoring bores (light_cone_sketch.py TUNNELS): 6 m and 9 m circular bores, flat bed 1.0 /
           1.5 m above the invert; score the lining + bed within +-4 m along.
  garage   parking garage: column grid, normal ceiling, open in plan; score ceiling, floor and column faces
           within a radius of the lamp.
  pit      track pit: trench 10 m between platform walls 2 m tall, a 0.5 m overhang (0.15 m slab) into the pit
           on both sides; score the underside of the overhangs within +-4 m along.
Operator geometry [ASSUMED, to confirm]: hands 1.1 m above the walking surface, lamp 1.0 m up the stick from the
hands, so the lamp sits at 2.1 m (vertical), 1.81 m and 0.71 m ahead (45 deg), 1.1 m and 1.0 m ahead (horizontal).
The yellow wedge is a cylinder (HALO-style) lamp's main band: +-30 deg about the plane square to its axis.

    python light_test_cases_sketch.py -> light_head_renders/test_cases_sketch.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

OUT = Path(__file__).resolve().parent / 'light_head_renders'
HANDS, ARM = 1.1, 1.0                                   # [ASSUMED]
CARRY = {'vertical': 0, '45° forward': 45, 'horizontal': 90}   # stick angle from vertical
CCOL = {'vertical': '#2c7fb8', '45° forward': '#d95f0e', 'horizontal': '#31a354'}
TUNNELS = ((6.0, 1.0), (9.0, 1.5)); HALF_L = 4.0
GARAGE_H, GRID, COL_W, GARAGE_R = 2.7, 8.5, 0.6, 10.0  # [ASSUMED] clear height, column grid, column size, radius
PIT_W, PLAT_H, OVER, SLAB = 10.0, 2.0, 0.5, 0.15        # [USER]
TARGET = '#e7298a'


def lamp(angle):
    a = np.radians(angle)
    return ARM * np.sin(a), HANDS + ARM * np.cos(a)     # (ahead, up)


def operator(ax, x0=0.0):
    """Stick figure walking +x (long sections), feet at 0."""
    k = dict(color='#555', lw=2, solid_capstyle='round')
    ax.plot([x0 - 0.15, x0, x0 + 0.15], [0, 0.85, 0], **k)                 # legs
    ax.plot([x0, x0], [0.85, 1.45], **k)                                    # torso
    ax.add_patch(Circle((x0, 1.6), 0.13, fc='none', ec='#555', lw=2))
    ax.plot([x0, x0 + 0.3], [1.35, HANDS], **k)                             # arm to the hands


def carries(ax, x0=0.0, band=True):
    for name, ang in CARRY.items():
        lx, lz = lamp(ang); c = CCOL[name]
        a = np.radians(ang)
        hx, hz = x0 + 0.3, HANDS
        ax.plot([hx - 0.5 * np.sin(a), x0 + lx + 0.3], [hz - 0.5 * np.cos(a), lz], color=c, lw=2.5)   # stick
        ax.add_patch(Rectangle((x0 + lx + 0.3 - 0.06, lz - 0.06), 0.12, 0.12, fc=c, ec='k', zorder=5))
        if band:
            mid = 90 - ang                                                   # the axis direction, math degrees
            for side in (mid + 90, mid - 90):
                ax.add_patch(Wedge((x0 + lx + 0.3, lz), 3.0, side - 30, side + 30, fc=c, alpha=0.08, ec='none'))


def tunnel_cross(ax):
    for (D, bed), ls in zip(TUNNELS, ('-', '--')):
        R = D / 2; yb = -R + bed
        th = np.linspace(0, 2 * np.pi, 400); x, y = R * np.cos(th), R * np.sin(th) - yb
        keep = y >= 0
        ax.plot(x[keep], y[keep], color=TARGET, lw=3 if ls == '-' else 1.5, ls=ls)
        hw = np.sqrt(R ** 2 - yb ** 2)
        ax.plot([-hw, hw], [0, 0], color=TARGET, lw=3 if ls == '-' else 1.5, ls=ls)
        ax.text(R * 0.72, R - yb - 0.2, f'Ø{D:.0f} m bore\nbed {bed} m above invert', fontsize=9, ha='left')
    ax.plot([-1, 1], [0.02, 0.02], color='#bbb', lw=6, solid_capstyle='butt')
    ax.text(0, 0.15, 'feet ±1 m\nnot scored', ha='center', fontsize=8, color='#777')
    for name, ang in CARRY.items():
        _, lz = lamp(ang)
        ax.plot(0, lz, 's', color=CCOL[name], ms=9, mec='k')
    ax.set_xlim(-5, 5.5); ax.set_ylim(-0.3, 8.0)
    ax.set_title('Tunnel: cross-section (pink = scored lining + bed, ±4 m along)', fontsize=11)


def tunnel_long(ax):
    D, bed = TUNNELS[0]; R = D / 2; crown = R - (-R + bed)
    ax.plot([-6, 6], [crown, crown], color=TARGET, lw=1.5); ax.plot([-6, 6], [0, 0], color=TARGET, lw=1.5)
    ax.axvspan(-HALF_L, HALF_L, color=TARGET, alpha=0.06)
    ax.text(0, crown + 0.15, f'crown (Ø{D:.0f} m bore)', ha='center', fontsize=9)
    ax.text(HALF_L, 0.3, '+4 m', fontsize=9); ax.text(-HALF_L, 0.3, '−4 m', fontsize=9, ha='right')
    operator(ax); carries(ax)
    ax.set_xlim(-6, 6); ax.set_ylim(-0.3, crown + 0.6)
    ax.set_title('Tunnel: long section, walking → (sticks: blue vertical, orange 45°, green horizontal)', fontsize=11)


def garage_plan(ax):
    for i in range(-2, 3):
        for j in range(-2, 3):
            ax.add_patch(Rectangle((i * GRID - COL_W / 2, j * GRID - COL_W / 2 + GRID / 2), COL_W, COL_W,
                                   fc=TARGET, ec='k'))
    ax.add_patch(Circle((0, 0), GARAGE_R, fc=TARGET, alpha=0.05, ec=TARGET, ls='--'))
    ax.annotate('', xy=(3, 0), xytext=(-3, 0), arrowprops=dict(arrowstyle='->', lw=2, color='#555'))
    ax.text(0, 0.4, 'walk down the aisle,\nmidway between column lines', ha='center', fontsize=9)
    ax.text(GARAGE_R * 0.72, -GARAGE_R * 0.8, f'scored radius {GARAGE_R:.0f} m\n(ceiling, floor,\ncolumn faces)',
            fontsize=9, color=TARGET)
    ax.text(-12.5, -12.3, f'{GRID} m grid, {COL_W} m columns', fontsize=9)
    ax.set_xlim(-13, 13); ax.set_ylim(-13, 13)
    ax.set_title('Garage: plan [grid and radius ASSUMED]', fontsize=11)


def garage_elev(ax):
    ax.plot([-9, 9], [GARAGE_H, GARAGE_H], color=TARGET, lw=3); ax.plot([-9, 9], [0, 0], color=TARGET, lw=3)
    for x in (-GRID, 0, GRID):                         # the column line 4.25 m to the side, behind the walker
        ax.add_patch(Rectangle((x - COL_W / 2, 0), COL_W, GARAGE_H, fc=TARGET, alpha=0.35, ec='k', zorder=0))
    ax.text(0, GARAGE_H + 0.1, f'ceiling {GARAGE_H} m clear [ASSUMED]', ha='center', fontsize=9)
    ax.text(-8.8, 0.15, '… open to ~infinity both ways', fontsize=9)
    operator(ax); carries(ax)
    ax.set_xlim(-9, 9); ax.set_ylim(-0.3, GARAGE_H + 0.5)
    ax.set_title(f'Garage: elevation along the aisle (column line {GRID / 2} m to the side, behind)', fontsize=11)


def pit_cross(ax):
    hw = PIT_W / 2
    for s in (-1, 1):
        plat = [(s * hw, 0), (s * hw, PLAT_H - SLAB), (s * (hw - OVER), PLAT_H - SLAB), (s * (hw - OVER), PLAT_H),
                (s * (hw + 2), PLAT_H), (s * (hw + 2), 0)]
        ax.add_patch(Polygon(plat, fc='#ccc', ec='k'))
        ax.plot([s * hw, s * (hw - OVER)], [PLAT_H - SLAB, PLAT_H - SLAB], color=TARGET, lw=5,
                solid_capstyle='butt')
    ax.plot([-hw - 2, hw + 2], [0, 0], color='k', lw=1)
    ax.text(hw - OVER / 2, PLAT_H + 0.15, 'platform', ha='center', fontsize=9)
    ax.annotate('overhang underside\n(scored, ±4 m along)', xy=(-(hw - OVER / 2), PLAT_H - SLAB),
                xytext=(-3.0, 2.9), fontsize=9, color=TARGET, arrowprops=dict(arrowstyle='->', color=TARGET))
    ax.text(0, -0.25, f'{PIT_W:.0f} m between platform walls', ha='center', fontsize=9)
    ax.text(hw + 0.1, 0.9, f'wall {PLAT_H:.0f} m\nslab {SLAB} m\nlip {OVER} m', fontsize=8)
    for name, ang in CARRY.items():
        _, lz = lamp(ang)
        ax.plot(0, lz, 's', color=CCOL[name], ms=9, mec='k', zorder=5)
        for s in (-1, 1):                                  # sight line to the back of the overhang underside
            ax.plot([0, s * hw], [lz, PLAT_H - SLAB], color=CCOL[name], lw=0.8, ls=':')
    ax.text(0.15, lamp(0)[1] + 0.12, 'vertical: lamp 2.1 m, above the 1.85 m underside:\nit cannot see the underside',
            fontsize=8, color=CCOL['vertical'])
    ax.set_xlim(-hw - 2, hw + 2); ax.set_ylim(-0.5, 3.6); ax.set_aspect('equal')
    ax.set_title('Pit: cross-section, operator on the centre line', fontsize=11)


def pit_long(ax):
    ax.plot([-6, 6], [PLAT_H - SLAB, PLAT_H - SLAB], color=TARGET, lw=3)
    ax.plot([-6, 6], [PLAT_H, PLAT_H], color='k', lw=1); ax.plot([-6, 6], [0, 0], color='k', lw=1)
    ax.axvspan(-HALF_L, HALF_L, color=TARGET, alpha=0.06)
    ax.text(-5.8, PLAT_H - SLAB - 0.22, 'overhang underside (5 m to the side)', fontsize=9, color=TARGET)
    operator(ax); carries(ax)
    ax.set_xlim(-6, 6); ax.set_ylim(-0.3, 3.0)
    ax.set_title('Pit: long section', fontsize=11)


if __name__ == '__main__':
    fig, axs = plt.subplots(3, 2, figsize=(20, 19), gridspec_kw=dict(width_ratios=[1, 1.4]))
    for f, ax in zip((tunnel_cross, tunnel_long, garage_plan, garage_elev, pit_cross, pit_long), axs.flat):
        f(ax); ax.set_aspect('equal'); ax.grid(alpha=0.25)
        ax.set_xlabel('m')
    fig.suptitle('Light scoring test cases (sketch for review): 3 sites x 3 carry angles.  Squares = lamp; '
                 'wedges = a cylinder lamp\'s ±30° band.  Operator: hands 1.1 m, lamp 1.0 m up the stick [ASSUMED]',
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = OUT / 'test_cases_sketch.png'; fig.savefig(out, dpi=70); print(out)
