"""Low-effort sketch of the first optic print (for direction review, not the model), 2026-12-19.

One clear-resin print, printed upside down (cap flat on the build plate):
  - 45 deg cone, mylar on its underside only, Ø18 hole at 12, Ø80 rim at 43; 2.75 mm wall (behind mylar: free);
  - rim ring where cone, cap and sleeve meet: the structural hub;
  - ring-ridged diffusing sleeve hanging from the rim to 12 (2 mm), thickened to 4 mm pillars at the four corner
    angles, each carrying a foot out to one of the cooler's 80 mm square CPU-plate screws [USER]: the foot pad is
    clamped under the same nut as the backplate tab, so lamp + helix stay one unit on or off the rig;
  - cap: flat top (printed face), ridges on its underside; underneath it a Ø35 boss and six tapered ribs; a
    counterbore from the top for the SMA bulkhead's nut + washers down to a FLOOR mm clamped floor;
  - RG316 straight from the bulkhead through a slot in the cone (open to the Ø18 hole) and out under the sleeve
    along -x, clear of the feet.
z is mm above the LED's emitting surface (backplate top 5.2, backplate tab top ~6.7 at the screws).

    python lamp_optic_v1_sketch.py -> light_head_renders/optic_v1_sketch.png
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

OUT = Path(__file__).resolve().parent / 'light_head_renders'
R_HOLE, Z_TIP, R_RIM = 9.0, 12.0, 40.0
Z_RIM = Z_TIP + (R_RIM - R_HOLE)                                 # 45 deg: 43
T_CONE, T_SLV, T_PIL, T_CAP = 2.75, 2.0, 4.0, 2.0               # walls [proposed]
Z_TOP = Z_RIM + T_CAP                                            # flat top of the cap, 45
BOSS_R, BOSS_T, CB_R, FLOOR, HOLE_R = 17.5, 5.0, 6.0, 1.75, 6.85 / 2   # boss total incl. cap; FLOOR [MEASURE]
N_RIB, RIB_W, RIB_R0, RIB_R1 = 6, 2.5, 17.5, 37.0
RING = (37.0, R_RIM + T_SLV, Z_RIM - 3.0)                       # rim ring: r0, r1, bottom z
SCREW = 40.0                                                     # [USER] 80 mm square: screws at (+-40, +-40)
SCREW_R = SCREW * np.sqrt(2)                                     # 56.6 from the axis
Z_TAB = 6.7                                                      # backplate tab top at the screws [model]
PAD_R, PAD_T, PAD_HOLE = 6.0, 3.0, 1.75                          # foot pad Ø12 x 3, M3 clearance Ø3.5
NUT_T = 2.4
HELIX = (12.5, 60.0, 13.75, 4.0)                                 # [USER] r, height, base r, base height
C_RES, C_MYL, C_DIF, C_HEAD, C_CAB = '#6fa8dc', '#b0b0b0', '#f6e3a1', '#555', '#c0392b'


def head(ax, diag=True):
    w = 47.5 * (np.sqrt(2) if diag else 1)
    ax.add_patch(Rectangle((-w, -38), 2 * w, 38, fc=C_HEAD, ec='k'))
    ax.add_patch(Rectangle((-17.4, -1.1), 34.85, 1.15, fc='#eee', ec='k'))
    ax.add_patch(Rectangle((-15, 0), 30, 0.2, fc='#f1c40f'))
    ax.add_patch(Rectangle((-25, 1.7), 50, 1.0, fc='#d6eaf8', ec='#5dade2'))     # glass
    for s in (-1, 1):                                                           # backplate body + jogged tab
        ax.add_patch(Polygon([(s * 15, 2.7), (s * 36, 2.7), (s * 39, 4.2), (s * 62, 4.2), (s * 62, Z_TAB),
                              (s * 38, Z_TAB), (s * 35, 5.2), (s * 15, 5.2)], fc='#222', ec='k', lw=0.5))
        ax.add_patch(Rectangle((s * SCREW_R - 3, -4.3), 6, Z_TAB - 2.5 + 4.3, fc='#999', ec='k', lw=0.5))  # stud boss
    ax.text(0, -20, 'AXP90 cooler (section on the diagonal)', ha='center', color='w', fontsize=9)


def section(ax):
    head(ax)
    zu = lambda r: Z_TIP + (r - R_HOLE)                                          # noqa: E731  cone underside
    dz = T_CONE * np.sqrt(2)
    for s in (-1, 1):
        # ribs (not on this plane: drawn behind, lighter)
        ax.add_patch(Polygon([(s * RIB_R0, Z_RIM), (s * RIB_R1, Z_RIM), (s * RIB_R0, Z_TOP - BOSS_T)],
                             fc=C_RES, alpha=0.35, ec='k', lw=0.4))
        # cone, clipped under the cap
        top = [(s * r, min(zu(r) + dz, Z_RIM)) for r in np.linspace(R_HOLE, R_RIM, 30)]
        ax.add_patch(Polygon([(s * R_HOLE, zu(R_HOLE))] + [(s * R_RIM, zu(R_RIM))] + top[::-1], fc=C_RES, ec='k', lw=0.8))
        ax.plot([s * R_HOLE, s * R_RIM], [zu(R_HOLE) - 0.3, zu(R_RIM) - 0.3], color=C_MYL, lw=3)
        # rim ring, pillar (this section is at a corner angle), sleeve beyond
        ax.add_patch(Rectangle((s * RING[0] if s > 0 else -RING[1], RING[2]), RING[1] - RING[0], Z_RIM - RING[2],
                               fc=C_RES, ec='k', lw=0.8))
        ax.add_patch(Rectangle((s * R_RIM if s > 0 else -R_RIM - T_PIL, Z_TIP), T_PIL, Z_RIM - Z_TIP, fc=C_RES,
                               ec='k', lw=0.8))
        # foot: web from the pillar foot down to the pad on the backplate tab, under the screw's nut
        x0, x1 = R_RIM, SCREW_R
        ax.add_patch(Polygon([(s * x0, Z_TIP), (s * (x0 + T_PIL), Z_TIP + 4), (s * (x1 - PAD_R), Z_TAB + PAD_T),
                              (s * (x1 + PAD_R), Z_TAB + PAD_T), (s * (x1 + PAD_R), Z_TAB), (s * (x1 - PAD_R), Z_TAB),
                              (s * x0, Z_TIP - 2.5)], fc=C_RES, ec='k', lw=0.8))
        ax.add_patch(Rectangle((s * x1 - PAD_HOLE, Z_TAB), 2 * PAD_HOLE, PAD_T, fc='w', ec='k', lw=0.5))
        ax.add_patch(Rectangle((s * x1 - 3.2, Z_TAB + PAD_T), 6.4, NUT_T, fc='#7f8c8d', ec='k'))       # nut
        ax.plot([s * x1, s * x1], [Z_TAB - 2, Z_TAB + PAD_T + NUT_T + 1.5], color='k', lw=2.5)       # screw
    ax.add_patch(Rectangle((-R_RIM - T_SLV, Z_RIM), 2 * (R_RIM + T_SLV), T_CAP, fc=C_DIF, ec='k', lw=0.8))  # cap
    # boss under the cap, counterbore from the flat top, hole
    ax.add_patch(Rectangle((-BOSS_R, Z_TOP - BOSS_T), 2 * BOSS_R, BOSS_T - T_CAP, fc=C_RES, ec='k', lw=0.8))
    z_floor0 = Z_TOP - BOSS_T
    ax.add_patch(Rectangle((-CB_R, z_floor0 + FLOOR), 2 * CB_R, BOSS_T - FLOOR + 0.05, fc='w', ec='k', lw=0.6))
    ax.add_patch(Rectangle((-HOLE_R, z_floor0 - 0.05), 2 * HOLE_R, FLOOR + 0.1, fc='w', ec='none'))
    # bulkhead (flange under the boss), nut + washers in the counterbore, helix on the flat top
    ax.add_patch(Rectangle((-4.5, z_floor0 - 6), 9, 6, fc='#d4ac0d', ec='k'))
    ax.add_patch(Rectangle((-HOLE_R + 0.3, z_floor0), 2 * HOLE_R - 0.6, 5 + FLOOR, fc='#d4ac0d', ec='k'))
    ax.add_patch(Rectangle((-4.6, z_floor0 + FLOOR), 9.2, 3.0, fc='#7f8c8d', ec='k'))
    r, h, rb, hb = HELIX
    ax.add_patch(Rectangle((-rb, Z_TOP), 2 * rb, hb, fc='#333', ec='k'))
    ax.add_patch(Rectangle((-r, Z_TOP + hb), 2 * r, h - hb, fc='none', ec='k', hatch='//'))
    ax.text(r + 2, Z_TOP + 30, 'helix Ø25 × 60\n(base Ø27.5)', fontsize=8)
    # cable, along -x (not on this plane): drawn dashed for reference
    path = [(-2, z_floor0 - 6), (-20, zu(20) + 1), (-44, 8.0), (-49, 7.0), (-49, -12)]
    ax.plot(*zip(*path), color=C_CAB, lw=2, ls='--')
    ax.text(-74, 22, 'RG316 (runs along −x,\nnot on this plane):\nslot in the cone open\nto the Ø18 hole, out\nunder the sleeve',
            fontsize=7.5, color=C_CAB)
    ax.text(SCREW_R - 6, Z_TAB + PAD_T + NUT_T + 3, 'foot pad on the backplate tab,\nunder the same nut (80 mm sq.)',
            fontsize=7.5, ha='center')
    for z, lab in ((Z_TIP, f'hole Ø{2 * R_HOLE:.0f} at {Z_TIP:.0f}'), (Z_RIM, f'rim Ø{2 * R_RIM:.0f} at {Z_RIM:.0f}'),
                   (Z_TOP, f'flat top {Z_TOP:.0f}')):
        ax.axhline(z, color='#ddd', lw=0.6, zorder=0); ax.text(72, z, lab, fontsize=8, va='center')
    ax.set_xlim(-76, 92); ax.set_ylim(-12, Z_TOP + HELIX[1] + 6); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_title('Section on the diagonal through two mount screws (mm above the LED surface).\n'
                 'blue = clear resin, grey line = mylar (cone underside), cream = ridged diffuser', fontsize=10)


def top(ax):
    ax.add_patch(Rectangle((-47.5, -47.25), 95, 94.5, fc=C_HEAD, alpha=0.25, ec='k'))
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = np.array([sx, sy]) / np.sqrt(2)
            p0, p1 = c * R_RIM, np.array([sx, sy]) * SCREW
            n = np.array([-c[1], c[0]])
            ax.add_patch(Polygon([p0 + n * 5, p1 + n * 4, p1 - n * 4, p0 - n * 5], fc=C_RES, ec='k', lw=0.6))
            ax.add_patch(Circle(p1, PAD_R, fc=C_RES, ec='k')); ax.add_patch(Circle(p1, PAD_HOLE, fc='w', ec='k'))
    ax.add_patch(Circle((0, 0), R_RIM + T_SLV, fc=C_DIF, ec='k'))
    for k in range(N_RIB):                                            # ribs under the cap (hidden)
        a = np.radians(30 + 60 * k); c, s_ = np.cos(a), np.sin(a)
        ax.plot([RIB_R0 * c, RIB_R1 * c], [RIB_R0 * s_, RIB_R1 * s_], color='#2c7fb8', lw=1.2, ls='--')
    ax.add_patch(Circle((0, 0), BOSS_R, fc='none', ec='#2c7fb8', ls='--'))
    ax.add_patch(Circle((0, 0), RING[0], fc='none', ec='#2c7fb8', ls=':'))
    ax.add_patch(Circle((0, 0), CB_R, fc='#e9d9a0', ec='k')); ax.add_patch(Circle((0, 0), HOLE_R, fc='w', ec='k'))
    ax.plot([-R_HOLE, -21], [0, 0], color=C_CAB, lw=4, alpha=0.6); ax.plot([-21, -52], [0, 0], color=C_CAB, lw=1.5)
    ax.text(-54, 3, 'cable', color=C_CAB, fontsize=8)
    ax.text(0, -R_RIM - 8, 'flat top; dashed = boss, ribs (6) and rim ring underneath; feet to the 80 mm square screws',
            ha='center', fontsize=8)
    ax.set_xlim(-58, 58); ax.set_ylim(-58, 58); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_title('Top view (printed face down)', fontsize=10)


def details(ax):
    x = np.linspace(0, 4 * 0.4, 400)
    prof = 0.15 * np.sqrt(np.clip(1 - ((x % 0.4) - 0.2) ** 2 / 0.2 ** 2, 0, 1))
    ax.fill_between(x * 10, 10, (T_SLV + prof) * 10, color=C_DIF, ec='k')
    ax.text(0, 31, 'sleeve wall ×10: 2 mm + ring ridges 0.4 pitch, 0.15 tall,\nrounded lens profile (cap: same, on its '
                   'underside)', fontsize=8)
    oz = -22                                                           # boss detail, upright
    ax.add_patch(Rectangle((-22, oz + BOSS_T - T_CAP), 44, T_CAP, fc=C_DIF, ec='k'))
    ax.add_patch(Rectangle((-BOSS_R + 5, oz), 2 * BOSS_R - 10, BOSS_T - T_CAP, fc=C_RES, ec='k'))
    ax.add_patch(Rectangle((-CB_R, oz + FLOOR), 2 * CB_R, BOSS_T - FLOOR, fc='w', ec='k'))
    ax.add_patch(Rectangle((-HOLE_R, oz), 2 * HOLE_R, FLOOR, fc='w', ec='k'))
    ax.text(-22, oz + 7, f'boss: Ø{2 * BOSS_R:.0f}, {BOSS_T:.0f} total (cap {T_CAP:.0f} + {BOSS_T - T_CAP:.0f} below), flat '
                         f'top;\ncounterbore Ø{2 * CB_R:.0f} from the top to a {FLOOR} mm floor [MEASURE the nut stack];'
                         f'\nhole Ø{2 * HOLE_R:.2f} (1/4"-36)', fontsize=8)
    ax.text(-22, oz - 9, f'foot pad Ø{2 * PAD_R:.0f} × {PAD_T:.0f} on the tab, Ø{2 * PAD_HOLE:.1f} hole: the screw needs '
                         f'~{PAD_T:.0f} mm more\nthread above the tab (longer M3 or a standoff) [CHECK]', fontsize=8)
    ax.set_xlim(-24, 24); ax.set_ylim(-34, 36); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Details', fontsize=10)


if __name__ == '__main__':
    fig = plt.figure(figsize=(25, 11))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 0.75])
    section(fig.add_subplot(gs[0])); top(fig.add_subplot(gs[1])); details(fig.add_subplot(gs[2]))
    fig.suptitle(f'Optic v1 (sketch for direction): single clear-blue print, upside down; 45° mylar cone Ø18 → Ø80, '
                 f'ridged sleeve + flat-top cap, boss + ribs underneath, feet to the 80 mm square screws', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / 'optic_v1_sketch.png'; fig.savefig(out, dpi=65); print(out)
