"""Sketch (for review, no numbers yet): 3 carry angles x 3 sites for scoring the light, 2026-12-19.

Carry angles (lamp axis = stick axis): vertical, 45 deg forward, horizontal (pointing the walking direction).
Sites:
  tunnel   the existing scoring bores (light_cone_sketch.py TUNNELS): 6 m and 9 m circular bores, flat bed 1.0 /
           1.5 m above the invert; score the lining + bed within +-4 m along.
  garage   parking garage: column grid, normal ceiling, open in plan; score ceiling, floor and column faces
           within a radius of the lamp.
  pit      track pit: trench 10 m between platform walls 2 m tall, a 0.5 m overhang (0.15 m slab) into the pit
           on both sides; the operator walks beside one wall (PIT_OP m from its face) with the lamp placed to see
           that wall's underside [USER]; score that underside within +-4 m along.
Operator geometry [ASSUMED, to confirm]: hands 1.1 m above the walking surface, lamp 1.0 m up the stick from the
hands, so the lamp sits at 2.1 m (vertical), 1.81 m and 0.71 m ahead (45 deg), 1.1 m and 1.0 m ahead (horizontal).
Glare rule [USER]: at every carry angle the light must not reach the operator's eyes, while forward and sideways
light stay even. From the lamp, the eyes sit 149-161 deg off the lamp axis in all three carries (computed here), so
the target lamp pattern is: even out to LIT deg off the axis, nothing beyond CUT deg (bottom row).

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
PIT_OP = 1.5                                            # [ASSUMED] operator's line from the wall face
EYE = 1.55                                              # [ASSUMED] eye height
LIT, CUT = 125, 140                                     # target pattern: even to LIT, dark past CUT (deg off axis)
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
        if band:                                                             # the dark (no-glare) cone, behind
            back = 90 - ang + 180
            ax.add_patch(Wedge((x0 + lx + 0.3, lz), 1.6, back - (180 - CUT), back + (180 - CUT), fc=c, alpha=0.15,
                               ec=c, lw=0.8))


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
    ax.set_title('Tunnel: long section, walking → (sticks: blue vertical, orange 45°, green horizontal;\n'
                 f'wedges = the dark cone behind each lamp, beyond {CUT}° off its axis)', fontsize=11)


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
        if s > 0:
            ax.plot([s * hw, s * (hw - OVER)], [PLAT_H - SLAB, PLAT_H - SLAB], color=TARGET, lw=5,
                    solid_capstyle='butt')
    ax.plot([-hw - 2, hw + 2], [0, 0], color='k', lw=1)
    ax.text(hw - OVER / 2, PLAT_H + 0.15, 'platform', ha='center', fontsize=9)
    ax.annotate('overhang underside\n(scored, ±4 m along)', xy=(hw - OVER / 2, PLAT_H - SLAB),
                xytext=(0.0, 2.9), fontsize=9, color=TARGET, arrowprops=dict(arrowstyle='->', color=TARGET))
    ax.text(0, -0.25, f'{PIT_W:.0f} m between platform walls', ha='center', fontsize=9)
    ax.text(hw + 0.1, 0.9, f'wall {PLAT_H:.0f} m\nslab {SLAB} m\nlip {OVER} m', fontsize=8)
    xo = hw - PIT_OP
    ax.plot([xo, xo], [0, 1.45], color='#555', lw=2); ax.add_patch(Circle((xo, 1.6), 0.13, fc='none', ec='#555', lw=2))
    for name, ang in CARRY.items():
        _, lz = lamp(ang)
        ax.plot(xo, lz, 's', color=CCOL[name], ms=9, mec='k', zorder=5)
        for xe in (hw - OVER, hw):                         # sight lines to both edges of the near underside
            ax.plot([xo, xe], [lz, PLAT_H - SLAB], color=CCOL[name], lw=0.8, ls=':')
    ax.text(xo - 0.1, 2.45, f'operator {PIT_OP} m from the wall face [ASSUMED];\nvertical carry puts the lamp '
            'above the 1.85 m underside', fontsize=8, ha='right', color=CCOL['vertical'])
    ax.set_xlim(-hw - 2, hw + 2); ax.set_ylim(-0.5, 3.6); ax.set_aspect('equal')
    ax.set_title('Pit: cross-section, walking beside the right-hand wall; scored = its underside', fontsize=11)


def pit_long(ax):
    ax.plot([-6, 6], [PLAT_H - SLAB, PLAT_H - SLAB], color=TARGET, lw=3)
    ax.plot([-6, 6], [PLAT_H, PLAT_H], color='k', lw=1); ax.plot([-6, 6], [0, 0], color='k', lw=1)
    ax.axvspan(-HALF_L, HALF_L, color=TARGET, alpha=0.06)
    ax.text(-5.8, PLAT_H - SLAB - 0.22, f'overhang underside (lip {PIT_OP - OVER} m to the side)', fontsize=9,
            color=TARGET)
    operator(ax); carries(ax)
    ax.set_xlim(-6, 6); ax.set_ylim(-0.3, 3.0)
    ax.set_title('Pit: long section', fontsize=11)


def carry_spec(ax, name):
    """One carry angle: the target pattern in the walking plane, and where the operator's eyes fall."""
    ang = CARRY[name]; c = CCOL[name]; lx, lz = lamp(ang); L = np.array([lx + 0.3, lz])
    operator(ax); carries(ax, band=False)
    for o in ax.lines[-6:]:
        if o.get_color() != c and o.get_color() != '#555':
            o.set_alpha(0.15)
    axis = 90 - ang
    ax.add_patch(Wedge(L, 2.2, axis - LIT, axis + LIT, fc='#f1c40f', alpha=0.35, ec='none'))
    for s in (-1, 1):
        lo, hi = sorted((axis + s * LIT, axis + s * CUT))
        ax.add_patch(Wedge(L, 2.2, lo, hi, fc='#f1c40f', alpha=0.12, ec='none'))
    ax.add_patch(Wedge(L, 2.2, axis + CUT, axis + 360 - CUT, fc='#333', alpha=0.25, ec='none'))
    ax.annotate('', xy=L + 0.6 * np.array([np.cos(np.radians(axis)), np.sin(np.radians(axis))]), xytext=L,
                arrowprops=dict(arrowstyle='->', lw=2, color=c))
    e = np.array([0.0, EYE]); d = (e - L) / np.linalg.norm(e - L)
    off = np.degrees(np.arccos(d @ np.array([np.cos(np.radians(axis)), np.sin(np.radians(axis))])))
    ax.plot(*e, 'o', color='r', ms=5); ax.plot([L[0], e[0]], [L[1], e[1]], 'r:', lw=1)
    ax.set_title(f'{name}: lit to {LIT}° off the axis (yellow), dark past {CUT}° (grey);\n'
                 f'eyes {off:.0f}° off the axis', fontsize=10)
    ax.set_xlim(-1.3, 3.6); ax.set_ylim(-0.2, 4.2)
    return off


def spec_plot(ax, offs):
    th = np.linspace(0, 180, 361)
    I = np.clip((CUT - th) / (CUT - LIT), 0, 1)
    ax.plot(th, I, color='#b7950b', lw=3, label='target: even, then cut off')
    for (name, o) in offs:
        ax.axvline(o, color=CCOL[name], ls='--', lw=1.5, label=f'eyes, {name} ({o:.0f}°)')
    ax.axvspan(90, 180, color='#999', alpha=0.08); ax.text(92, 0.05, 'behind the LED plane\n(cooler side)', fontsize=8)
    ax.set_xlabel('angle off the lamp axis (deg)'); ax.set_ylabel('relative intensity'); ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.15); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='lower left')
    ax.set_title('Target lamp pattern (same for every carry; the stick turns it)', fontsize=10)


if __name__ == '__main__':
    fig = plt.figure(figsize=(22, 25))
    gs = fig.add_gridspec(4, 8, height_ratios=[1, 1, 0.8, 0.85])
    rows = ((tunnel_cross, tunnel_long), (garage_plan, garage_elev), (pit_cross, pit_long))
    for i, (fl, fr) in enumerate(rows):
        for f, sl in ((fl, slice(0, 3)), (fr, slice(3, 8))):
            ax = fig.add_subplot(gs[i, sl]); f(ax); ax.set_aspect('equal'); ax.grid(alpha=0.25); ax.set_xlabel('m')
    offs = []
    for k, name in enumerate(CARRY):
        ax = fig.add_subplot(gs[3, 2 * k:2 * k + 2]); offs.append((name, carry_spec(ax, name)))
        ax.set_aspect('equal'); ax.grid(alpha=0.25)
    spec_plot(fig.add_subplot(gs[3, 6:8]), offs)
    fig.suptitle('Light scoring test cases (sketch for review): 3 sites x 3 carry angles.  Squares = lamp.  '
                 'Operator: hands 1.1 m, lamp 1.0 m up the stick, eyes 1.55 m [ASSUMED]', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    out = OUT / 'test_cases_sketch.png'; fig.savefig(out, dpi=62); print(out)
