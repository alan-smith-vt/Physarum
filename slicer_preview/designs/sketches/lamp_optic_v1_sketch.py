"""Low-effort sketch of the first optic print (for direction review, not the model), 2026-12-19.

One clear-resin print: 45 deg mirror cone (mylar on its underside only) with an Ø18 hole, Ø80 rim; ring-ridged
diffusing sleeve hanging from the rim; diffusing cap with a Ø35 boss for the helix's SMA bulkhead (clamped by its
own nut + washers in a counterbore) and radial ribs; an open slot from the Ø18 hole up the cone for the RG316,
which then runs under the mylar and out under the sleeve. Dimensions from LIGHT_COOLING_HANDOFF.md; z is mm above
the LED's emitting surface (backplate top 5.2). Mount to the cooler not decided: drawn as one option (feet on the
backplate studs via M3 coupling nuts).

    python lamp_optic_v1_sketch.py -> light_head_renders/optic_v1_sketch.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

OUT = Path(__file__).resolve().parent / 'light_head_renders'
R_HOLE, Z_TIP, ALPHA, R_RIM = 9.0, 12.0, 45.0, 40.0
Z_RIM = Z_TIP + (R_RIM - R_HOLE) / np.tan(np.radians(ALPHA))      # 43
T = 1.5                                                          # wall [GUESS]
BOSS_R, BOSS_H, CB_R, FLOOR, HOLE_R = 17.5, 5.0, 6.0, 1.75, 6.85 / 2
N_RIB, RIB_W, RIB_R = 6, 2.0, 32.0
SLOT_W, SLOT_L = 3.0, 14.0
RIDGE_P, RIDGE_H = 0.4, 0.15
HELIX = (12.5, 60.0, 13.75, 4.0)                                 # helix r, height, base r, base height [USER]
STUD_R = 39 * np.sqrt(2)
C_RES, C_MYL, C_DIF, C_HEAD = '#6fa8dc', '#c0c0c0', '#f6e3a1', '#555'


def head(ax):
    ax.add_patch(Rectangle((-47.5, -38), 95, 38 + 0.0, fc=C_HEAD, ec='k'))        # cooler (top at the LED plane, approx)
    ax.add_patch(Rectangle((-17.4, -1.1), 34.85, 1.15, fc='#eee', ec='k'))       # LED
    ax.add_patch(Rectangle((-15, 0), 30, 0.2, fc='#f1c40f'))
    ax.add_patch(Rectangle((-25, 1.7), 50, 1.0, fc='#d6eaf8', ec='#5dade2'))     # glass
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * 12.5 if s > 0 else -26.5, 2.7), 14, 2.5, fc='#222'))   # backplate
    ax.text(0, -20, 'AXP90 cooler', ha='center', color='w', fontsize=9)


def section(ax):
    head(ax)
    for s in (-1, 1):
        cone = [(s * R_HOLE, Z_TIP), (s * R_RIM, Z_RIM), (s * R_RIM, Z_RIM + T), (s * (R_HOLE - T * 0.7), Z_TIP + T * 1.0)]
        ax.add_patch(Polygon(cone, fc=C_RES, ec='k', lw=0.8))
        ax.plot([s * R_HOLE, s * R_RIM], [Z_TIP - 0.3, Z_RIM - 0.3], color=C_MYL, lw=3)          # mylar, underside
        ax.add_patch(Rectangle((s * R_RIM - (T if s > 0 else 0), Z_TIP), T, Z_RIM - Z_TIP + T, fc=C_DIF, ec='k', lw=0.8))
        ax.add_patch(Rectangle((s * BOSS_R if s < 0 else CB_R, Z_RIM + T), BOSS_R - CB_R, BOSS_H - T, fc=C_RES, ec='k'))
        ax.add_patch(Polygon([(s * BOSS_R, Z_RIM + T), (s * RIB_R, Z_RIM + T), (s * BOSS_R, Z_RIM + BOSS_H)],
                             fc=C_RES, ec='k', lw=0.6, alpha=0.6))                              # rib (behind)
    ax.add_patch(Rectangle((-R_RIM, Z_RIM), 2 * R_RIM, T, fc=C_DIF, ec='k', lw=0.8))           # cap
    ax.add_patch(Rectangle((-CB_R, Z_RIM + T), 2 * CB_R, FLOOR - T if FLOOR > T else 0.01, fc=C_RES))
    ax.add_patch(Rectangle((-HOLE_R, Z_RIM - 0.2), 2 * HOLE_R, T + 0.4, fc='w', ec='none'))     # SMA hole
    # bulkhead + nut + helix
    ax.add_patch(Rectangle((-4.5, Z_RIM - 6), 9, 6, fc='#d4ac0d', ec='k'))
    ax.add_patch(Rectangle((-HOLE_R + 0.3, Z_RIM), 2 * HOLE_R - 0.6, 5 + FLOOR, fc='#d4ac0d', ec='k'))
    ax.add_patch(Rectangle((-4.6, Z_RIM + FLOOR + 0.1), 9.2, 3.2, fc='#7f8c8d', ec='k'))
    r, h, rb, hb = HELIX; zb = Z_RIM + BOSS_H
    ax.add_patch(Rectangle((-rb, zb), 2 * rb, hb, fc='#333', ec='k'))
    ax.add_patch(Rectangle((-r, zb + hb), 2 * r, h - hb, fc='none', ec='k', hatch='//'))
    ax.text(r + 2, zb + 30, 'helix Ø25 × 60\n(base Ø27.5)', fontsize=8)
    # cable: bulkhead -> down through the chamber to the slot by the hole -> under the mylar up the underside
    # -> (b) out through a notch at the top of the sleeve, down the outside;  (a) alternative: straight out under
    # the sleeve's bottom edge, across the bright zone above the window
    zi = lambda rr: Z_TIP + (rr - R_HOLE) + T + 0.9                                         # noqa: E731
    zu = lambda rr: Z_TIP + (rr - R_HOLE) - 0.9                                             # noqa: E731
    path = [(-3, Z_RIM - 6), (-6, Z_RIM - 12), (-9, zi(14)), (-12, zi(12)), (-10.8, Z_TIP + 1.0),
            (-12, zu(12)), (-37.5, zu(37.5)), (-40.8, Z_RIM - 3.2), (-42.5, Z_RIM - 6), (-42.5, 4), (-62, 4)]
    ax.plot(*zip(*path), color='#8e44ad', lw=2.2)
    ax.plot([-12, -30, -41, -62], [zu(12), Z_TIP - 1.5, Z_TIP - 2.5, Z_TIP - 2.5], color='#8e44ad', lw=1.2, ls=':')
    ax.text(-64, Z_TIP - 6.5, '(a) alt.: out under the sleeve\n(crosses the bright zone)', fontsize=7.5,
            color='#8e44ad')
    ax.text(-64, Z_RIM + 2, '(b) notch at the top\nof the sleeve, then\ndown the outside', fontsize=7.5,
            color='#8e44ad')
    ax.annotate('slot open to the Ø18 hole\n(cable lays in sideways)', xy=(-10.8, Z_TIP + 1.2), xytext=(-60, 31),
                fontsize=8, color='#8e44ad', arrowprops=dict(arrowstyle='->', color='#8e44ad'))
    ax.annotate('under the mylar', xy=(-26, zu(26)), xytext=(-60, 22), fontsize=8, color='#8e44ad',
                arrowprops=dict(arrowstyle='->', color='#8e44ad'))
    # mount option: feet to the studs
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * R_RIM if s > 0 else -STUD_R - 4, Z_TIP - 0.5), STUD_R + 4 - R_RIM, 2.5,
                               fc='none', ec='#16a085', ls='--'))
        ax.add_patch(Rectangle((s * STUD_R - 2.5, 5.2), 5, Z_TIP - 5.7, fc='none', ec='#16a085', ls='--'))
    ax.text(41, 3, 'mount option: feet on the\nstuds via M3 coupling nuts\n(stud at r 55, drawn on the\nsection plane) [TBD]',
            fontsize=7.5, color='#16a085')
    # light paths, schematic
    for ang in (-35, -15, 15, 35):
        a = np.radians(ang)
        ax.annotate('', xy=(8 * np.sin(a), 5.2 + 8 * np.cos(a)), xytext=(0, 5.2),
                    arrowprops=dict(arrowstyle='->', color='#f39c12', lw=1))
    for z, lab, col in ((Z_TIP, f'hole Ø{2 * R_HOLE:.0f} at {Z_TIP:.0f}', 'k'), (Z_RIM, f'rim Ø{2 * R_RIM:.0f} at {Z_RIM:.0f}', 'k')):
        ax.axhline(z, color='#ccc', lw=0.6, zorder=0)
        ax.text(66, z, lab, fontsize=8, va='center')
    ax.set_xlim(-66, 82); ax.set_ylim(-12, Z_RIM + BOSS_H + HELIX[1] + 6); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_title('Section (mm above the LED surface). blue = clear resin, grey line = mylar (underside only),\n'
                 'cream = ring-ridged diffuser (sleeve + cap), purple = RG316', fontsize=10)


def top(ax):
    ax.add_patch(Rectangle((-47.5, -47.25), 95, 94.5, fc=C_HEAD, alpha=0.25, ec='k'))
    ax.add_patch(Circle((0, 0), R_RIM, fc=C_DIF, ec='k'))
    for k in range(N_RIB):
        a = np.radians(30 + 60 * k)
        c, s_ = np.cos(a), np.sin(a)
        ax.add_patch(Polygon([(BOSS_R * c - RIB_W / 2 * s_, BOSS_R * s_ + RIB_W / 2 * c),
                              (RIB_R * c - RIB_W / 2 * s_, RIB_R * s_ + RIB_W / 2 * c),
                              (RIB_R * c + RIB_W / 2 * s_, RIB_R * s_ - RIB_W / 2 * c),
                              (BOSS_R * c + RIB_W / 2 * s_, BOSS_R * s_ - RIB_W / 2 * c)], fc=C_RES, ec='k', lw=0.6))
    ax.add_patch(Circle((0, 0), BOSS_R, fc=C_RES, ec='k')); ax.add_patch(Circle((0, 0), CB_R, fc='#9cc3e5', ec='k'))
    ax.add_patch(Circle((0, 0), HOLE_R, fc='w', ec='k'))
    ax.add_patch(Circle((0, 0), R_HOLE, fc='none', ec='k', ls=':'))
    ax.add_patch(Wedge((0, 0), R_HOLE + 14, 177, 183, width=14, fc='#8e44ad', alpha=0.5))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Circle((sx * 39, sy * 39), 3.2, fc='#7f8c8d', ec='k'))
            ax.plot([sx * 28.3, sx * 39], [sy * 28.3, sy * 39], color='#16a085', lw=5, alpha=0.5)
    ax.text(0, -R_RIM - 6, 'Ø80 rim; ribs on top of the cap; dotted = Ø18 hole below; purple = cable slot',
            ha='center', fontsize=8)
    ax.text(41, 41, 'stud', fontsize=8)
    ax.set_xlim(-55, 55); ax.set_ylim(-55, 55); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_title('Top view (mount feet to the 4 studs, green, = option)', fontsize=10)


def details(ax):
    # ridge profile (sleeve wall, 10x)
    x = np.linspace(0, 4 * RIDGE_P, 400)
    prof = RIDGE_H * np.sqrt(np.clip(1 - ((x % RIDGE_P) - RIDGE_P / 2) ** 2 / (RIDGE_P / 2) ** 2, 0, 1))
    ax.fill_between(x * 10, 0, (T + prof) * 10 - 10, color=C_DIF, ec='k')
    ax.text(0, 8, f'sleeve wall, 10× : {T} mm + ring ridges {RIDGE_P} mm pitch, {RIDGE_H} mm tall\n'
                  '(rounded cylinder-lens profile; rings around the axis)', fontsize=8)
    # boss detail
    ox, oz = 0, -40
    ax.add_patch(Rectangle((ox - BOSS_R, oz), 2 * BOSS_R, BOSS_H, fc=C_RES, ec='k'))
    ax.add_patch(Rectangle((ox - CB_R, oz + FLOOR), 2 * CB_R, BOSS_H - FLOOR, fc='w', ec='k'))
    ax.add_patch(Rectangle((ox - HOLE_R, oz), 2 * HOLE_R, FLOOR, fc='w', ec='k'))
    ax.add_patch(Rectangle((ox - 22, oz - T), 44, T, fc=C_DIF, ec='k'))
    ax.text(ox - 22, oz + 7, f'boss Ø{2 * BOSS_R:.0f} × {BOSS_H:.0f}; counterbore Ø{2 * CB_R:.0f} to a {FLOOR} mm floor '
                             f'[= 5 mm thread − nut/washers: MEASURE];\nhole Ø{2 * HOLE_R:.2f} (1/4"-36, '
                             'prints ~0.35 under)', fontsize=8)
    ax.set_xlim(-25, 25); ax.set_ylim(-48, 20); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Details', fontsize=10)


if __name__ == '__main__':
    fig = plt.figure(figsize=(24, 11))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 0.8])
    section(fig.add_subplot(gs[0])); top(fig.add_subplot(gs[1])); details(fig.add_subplot(gs[2]))
    fig.suptitle('Optic v1, single clear-blue print (sketch for direction): 45° mylar cone, Ø18 hole at 12, Ø80 rim at '
                 f'{Z_RIM:.0f}; ridged sleeve + cap; helix boss with SMA bulkhead; cable under the mylar', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / 'optic_v1_sketch.png'; fig.savefig(out, dpi=65); print(out)
