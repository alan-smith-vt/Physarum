"""Low-effort sketch of the first optic print (for direction review, not the model), 2026-12-19.

One clear-resin print, printed upside down (cap flat on the build plate):
  - 45 deg cone, mylar on its underside only, Ø18 hole at 12, Ø80 rim at 43; 2.75 mm wall (behind mylar: free);
  - shell (cap + 7 mm 45 deg chamfer + sleeve) with an even 2 mm wall, no solid corner (a thick clear corner would
    act as a light guide and glow as a ring); the cone joins the inner chamfer face (r ~37, z ~40);
  - ring-ridged diffusing sleeve hanging from the chamfer to 12 (2 mm), with 4 mm pillars outside it at the four corner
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
BOSS_R, BOSS_T, CB_R, HOLE_R = 17.5, 5.0, 6.0, 6.85 / 2       # boss total incl. cap; hole for 1/4"-36 (+0.35 print)
SMA_THREAD, SMA_HEX_T, SMA_HEX_AF, NUT_STACK, SPARE = 11.0, 2.0, 8.0, 3.3, 5.0   # [USER] thread 11 + 2 mm fixed hex;
                                                                 # nut + flat + spring washer 3.3 compressed; 5 mm of
                                                                 # thread left free with the helix seated [USER]
FLOOR = SPARE - NUT_STACK                                        # clamped boss floor: 1.7 mm
SMA_BODY = (6.5 / 2, 7.0, 4.6 / 2, 10.0)                         # rear body r, length; crimp ferrule r, length [GUESS]
CHAMF = 7.0                                                      # [USER] 45 deg outer chamfer, cap -> sleeve
R_OUT = R_RIM + T_SLV                                            # shell outer radius 42 (inner 40 = the optic's R)
K_IN = T_SLV * np.tan(np.radians(22.5))                          # inner chamfer offset for an even 2 mm wall
R_FLAT_O, Z_CH_O = R_OUT - CHAMF, Z_TOP - CHAMF                 # outer chamfer: (35, 45) -> (42, 38)
R_FLAT_I, Z_CH_I = R_FLAT_O - K_IN, Z_CH_O - K_IN               # inner chamfer: (34.2, 43) -> (40, 37.2)
R_JOIN = (Z_RIM + R_FLAT_I - Z_TIP + R_HOLE) / 2                 # cone underside meets the inner chamfer face
Z_JOIN = Z_TIP + R_JOIN - R_HOLE                                 #   (r 37.1, z 40.1)
N_RIB, RIB_W, RIB_R0, RIB_R1 = 6, 2.5, 17.5, R_FLAT_I            # ribs run out to the chamfer
SCREW = 40.0                                                     # [USER] 80 mm square: screws at (+-40, +-40)
SCREW_R = SCREW * np.sqrt(2)                                     # 56.6 from the axis
Z_TAB = 6.7                                                      # backplate tab top at the screws [model]
PAD_R, PAD_T, PAD_HOLE = 6.0, 3.0, 3.25 / 2                      # foot pad Ø12 x 3; M2.5 [USER]: Ø2.9 + 0.35 print
NUT_T = 2.0                                                      # M2.5 nut
SCREW_FREE = 5.5                                                 # [USER] thread free above the nuts today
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
        ax.add_patch(Polygon([(s * RIB_R0, Z_RIM), (s * RIB_R1, Z_RIM), (s * RIB_R1, Z_RIM - 0.8), (s * RIB_R0, Z_TOP - BOSS_T)],
                             fc=C_RES, alpha=0.35, ec='k', lw=0.4))
        # shell: flat cap -> 45 deg chamfer -> sleeve, an even 2 mm wall (no solid corner to act as a light guide)
        shell = [(0, Z_TOP), (s * R_FLAT_O, Z_TOP), (s * R_OUT, Z_CH_O), (s * R_OUT, Z_TIP), (s * R_RIM, Z_TIP),
                 (s * R_RIM, Z_CH_I), (s * R_FLAT_I, Z_RIM), (0, Z_RIM)]
        ax.add_patch(Polygon(shell, fc=C_DIF, ec='k', lw=0.8))
        # cone: even wall, its underside meets the inner chamfer face at (R_JOIN, Z_JOIN)
        r_top = (Z_RIM + R_FLAT_I - (Z_TIP - R_HOLE + dz)) / 2         # top face meets the chamfer
        ax.add_patch(Polygon([(s * R_HOLE, zu(R_HOLE)), (s * R_JOIN, Z_JOIN), (s * r_top, zu(r_top) + dz),
                              (s * R_HOLE, zu(R_HOLE) + dz)], fc=C_RES, ec='k', lw=0.8))
        ax.plot([s * R_HOLE, s * R_JOIN], [zu(R_HOLE) - 0.3, Z_JOIN - 0.3], color=C_MYL, lw=3)
        # pillar at this corner angle, outside the sleeve, its top chamfered at 45 deg too
        ax.add_patch(Polygon([(s * R_OUT, Z_TIP), (s * (R_OUT + T_PIL - 2), Z_TIP), (s * (R_OUT + T_PIL - 2), Z_CH_O - 2),
                              (s * R_OUT, Z_CH_O)], fc=C_RES, ec='k', lw=0.8))
        # foot: web from the pillar foot down to the pad on the backplate tab, under the screw's nut
        x0, x1 = R_OUT - 1, SCREW_R
        ax.add_patch(Polygon([(s * x0, Z_TIP), (s * (x0 + T_PIL), Z_TIP + 4), (s * (x1 - PAD_R), Z_TAB + PAD_T),
                              (s * (x1 + PAD_R), Z_TAB + PAD_T), (s * (x1 + PAD_R), Z_TAB), (s * (x1 - PAD_R), Z_TAB),
                              (s * x0, Z_TIP - 2.5)], fc=C_RES, ec='k', lw=0.8))
        ax.add_patch(Rectangle((s * x1 - PAD_HOLE, Z_TAB), 2 * PAD_HOLE, PAD_T, fc='w', ec='k', lw=0.5))
        ax.add_patch(Rectangle((s * x1 - 3.2, Z_TAB + PAD_T), 6.4, NUT_T, fc='#7f8c8d', ec='k'))       # nut
        ax.plot([s * x1, s * x1], [Z_TAB - 2, Z_TAB + PAD_T + NUT_T + 1.5], color='k', lw=2.5)       # screw
    # boss under the cap, counterbore from the flat top, hole
    ax.add_patch(Rectangle((-BOSS_R, Z_TOP - BOSS_T), 2 * BOSS_R, BOSS_T - T_CAP, fc=C_RES, ec='k', lw=0.8))
    z_floor0 = Z_TOP - BOSS_T
    ax.add_patch(Rectangle((-CB_R, z_floor0 + FLOOR), 2 * CB_R, BOSS_T - FLOOR + 0.05, fc='w', ec='k', lw=0.6))
    ax.add_patch(Rectangle((-HOLE_R, z_floor0 - 0.05), 2 * HOLE_R, FLOOR + 0.1, fc='w', ec='none'))
    # SMA bulkhead: fixed hex under the boss, thread up through the floor, nut stack in the counterbore
    sma(ax, 0, z_floor0)
    r, h, rb, hb = HELIX
    ax.add_patch(Rectangle((-rb, Z_TOP), 2 * rb, hb, fc='#333', ec='k', alpha=0.85))
    ax.add_patch(Rectangle((-r, Z_TOP + hb), 2 * r, h - hb, fc='none', ec='k', hatch='//'))
    ax.text(r + 2, Z_TOP + 30, 'helix Ø25 × 60\n(base Ø27.5)', fontsize=8)
    # cable, along -x (not on this plane): drawn dashed for reference
    zf = z_floor0 - SMA_HEX_T - SMA_BODY[1] - SMA_BODY[3]
    path = [(-6, zf - 3), (-13, zf - 5), (-44, 8.0), (-49, 7.0), (-49, -12)]   # through the slot by the hole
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
    ax.add_patch(Circle((0, 0), R_OUT, fc=C_DIF, ec='k')); ax.add_patch(Circle((0, 0), R_FLAT_O, fc='#f9edc2', ec='#999', lw=0.8))
    for k in range(N_RIB):                                            # ribs under the cap (hidden)
        a = np.radians(30 + 60 * k); c, s_ = np.cos(a), np.sin(a)
        ax.plot([RIB_R0 * c, RIB_R1 * c], [RIB_R0 * s_, RIB_R1 * s_], color='#2c7fb8', lw=1.2, ls='--')
    ax.add_patch(Circle((0, 0), BOSS_R, fc='none', ec='#2c7fb8', ls='--'))
    ax.add_patch(Circle((0, 0), CB_R, fc='#e9d9a0', ec='k')); ax.add_patch(Circle((0, 0), HOLE_R, fc='w', ec='k'))
    ax.plot([-R_HOLE, -21], [0, 0], color=C_CAB, lw=4, alpha=0.6); ax.plot([-21, -52], [0, 0], color=C_CAB, lw=1.5)
    ax.text(-54, 3, 'cable', color=C_CAB, fontsize=8)
    ax.text(0, -R_RIM - 8, 'flat top Ø70, 45° chamfer to Ø84; dashed = boss + 6 ribs underneath; feet to the 80 mm square screws',
            ha='center', fontsize=8)
    ax.set_xlim(-58, 58); ax.set_ylim(-58, 58); ax.set_aspect('equal'); ax.grid(alpha=0.2)
    ax.set_title('Top view (printed face down)', fontsize=10)


def sma(ax, x0, zb, label=False):
    """SMA female bulkhead (RG316): rear body + ferrule below, fixed hex against the boss underside at zb, 1/4"-36
    thread up through the FLOOR, nut + flat + spring washer in the counterbore, rest of the thread above."""
    rb, lb, rf, lf = SMA_BODY; tr = 6.35 / 2
    ax.add_patch(Rectangle((x0 - rf, zb - SMA_HEX_T - lb - lf), 2 * rf, lf, fc='#b7950b', ec='k', lw=0.6))   # ferrule
    ax.add_patch(Rectangle((x0 - rb, zb - SMA_HEX_T - lb), 2 * rb, lb, fc='#d4ac0d', ec='k', lw=0.6))        # body
    ax.add_patch(Rectangle((x0 - SMA_HEX_AF / 2, zb - SMA_HEX_T), SMA_HEX_AF, SMA_HEX_T, fc='#d4ac0d', ec='k'))  # hex
    ax.add_patch(Rectangle((x0 - tr, zb), 2 * tr, SMA_THREAD, fc='#f4d03f', ec='k', lw=0.6, hatch='---'))     # thread
    ax.add_patch(Rectangle((x0 - 5.5, zb + FLOOR), 11, 0.6, fc='#aaa', ec='k', lw=0.5))                       # flat washer
    ax.add_patch(Rectangle((x0 - 5.0, zb + FLOOR + 0.6), 10, 0.7, fc='#888', ec='k', lw=0.5))                 # spring
    ax.add_patch(Rectangle((x0 - SMA_HEX_AF / 2, zb + FLOOR + 1.3), SMA_HEX_AF, NUT_STACK - 1.3, fc='#7f8c8d', ec='k'))
    zf = zb - SMA_HEX_T - lb - lf                                                         # cable leaves the ferrule
    ax.plot([x0, x0 - 2.0, x0 - 6.0], [zf, zf - 2.0, zf - 3.0], color=C_CAB, lw=2.5)
    if label:
        z = zb
        for zz, txt in ((z - SMA_HEX_T - lb - lf / 2, f'crimp ferrule ~Ø{2 * rf:.1f} [GUESS]'),
                        (z - SMA_HEX_T - lb / 2, f'rear body ~Ø{2 * rb:.1f} [GUESS]'),
                        (z - SMA_HEX_T / 2, f'fixed hex {SMA_HEX_T:.0f} mm (AF ~{SMA_HEX_AF:.0f} [GUESS]) against the boss'),
                        (z + FLOOR / 2, f'boss floor {FLOOR:.1f} = {SPARE:.0f} spare − {NUT_STACK} nut stack'),
                        (z + FLOOR + NUT_STACK / 2, f'nut + flat + spring washer {NUT_STACK} (compressed), flush'),
                        (z + BOSS_T + (SMA_THREAD - BOSS_T) / 2, f'{SMA_THREAD - BOSS_T:.0f} mm of thread for the helix'
                                                                f' (11 − 1.7 − 3.3)')):
            ax.annotate(txt, xy=(x0 + 4, zz), xytext=(x0 + 15, zz), fontsize=7.5, va='center',
                        arrowprops=dict(arrowstyle='-', color='#666', lw=0.6))


def details(ax):
    x = np.linspace(0, 4 * 0.4, 400)
    prof = 0.15 * np.sqrt(np.clip(1 - ((x % 0.4) - 0.2) ** 2 / 0.2 ** 2, 0, 1))
    ax.fill_between(x * 10 - 30, 34, 34 + (T_SLV + prof) * 10, color=C_DIF, ec='k')
    ax.text(-30, 60, 'sleeve wall ×10: 2 mm + ring ridges 0.4 pitch, 0.15 tall, rounded lens\nprofile (the cap: same, '
                     'on its underside)', fontsize=8)
    # boss + SMA at 1:1 (scaled 2x in this panel)
    S = 2.0; oz = -20
    tr = lambda *a: a                                                                     # noqa: E731
    ax.add_patch(Rectangle((-26 * S / 2, oz + (BOSS_T - T_CAP) * S), 26 * S, T_CAP * S, fc=C_DIF, ec='k'))
    ax.add_patch(Rectangle((-BOSS_R * S * 0.7, oz), 2 * BOSS_R * S * 0.7, (BOSS_T - T_CAP) * S, fc=C_RES, ec='k'))
    ax.add_patch(Rectangle((-CB_R * S, oz + FLOOR * S), 2 * CB_R * S, (BOSS_T - FLOOR) * S, fc='w', ec='k'))
    ax.add_patch(Rectangle((-HOLE_R * S, oz), 2 * HOLE_R * S, FLOOR * S, fc='w', ec='k'))
    import matplotlib.transforms as mt
    t = mt.Affine2D().scale(S).translate(0, oz) + ax.transData
    before = len(ax.patches); nl = len(ax.lines)
    sma(ax, 0, 0)
    for p in ax.patches[before:]:
        p.set_transform(t)
    for ln in ax.lines[nl:]:
        ln.set_transform(t)
    labels = ((-SMA_HEX_T - SMA_BODY[1] - SMA_BODY[3] / 2, f'crimp ferrule ~Ø{2 * SMA_BODY[2]:.1f} [GUESS]'),
              (-SMA_HEX_T - SMA_BODY[1] / 2, f'rear body ~Ø{2 * SMA_BODY[0]:.1f} [GUESS]'),
              (-SMA_HEX_T / 2, f'fixed hex {SMA_HEX_T:.0f} mm, AF ~{SMA_HEX_AF:.0f} [GUESS], against the boss'),
              (FLOOR / 2, f'boss floor {FLOOR:.1f} = {SPARE:.0f} spare − {NUT_STACK} nut stack'),
              (FLOOR + NUT_STACK / 2, f'nut + flat + spring washer {NUT_STACK} compressed: flush with the top'),
              (BOSS_T + (SMA_THREAD - BOSS_T) / 2, f'{SMA_THREAD - BOSS_T:.0f} mm of thread left for the helix'))
    for zz, txt in labels:
        ax.annotate(txt, xy=(5 * S, oz + zz * S), xytext=(14 * S, oz + zz * S), fontsize=7.5, va='center',
                    arrowprops=dict(arrowstyle='-', color='#666', lw=0.6))
    ax.text(-30, oz - 52, f'2× scale. Counterbore Ø{2 * CB_R:.0f} × {BOSS_T - FLOOR:.1f} deep from the flat top; hole '
                          f'Ø{2 * HOLE_R:.2f}\n(1/4"-36, printed ~0.35 under). Hex + body + ferrule hang in the chamber '
                          f'(~{SMA_HEX_T + SMA_BODY[1] + SMA_BODY[3]:.0f} mm).', fontsize=8)
    ax.text(-30, oz - 66, f'Feet: M2.5 [USER]; pad {PAD_T:.0f} mm + nut {NUT_T:.0f} mm = {PAD_T + NUT_T:.0f} of the '
                          f'{SCREW_FREE + NUT_T:.1f} mm free above the tab\n(nut {NUT_T:.0f} + {SCREW_FREE} clear today): '
                          f'{SCREW_FREE + NUT_T - PAD_T - NUT_T:.1f} mm to spare. Pad hole Ø{2 * PAD_HOLE:.2f}.',
            fontsize=8)
    ax.set_xlim(-32, 80); ax.set_ylim(-90, 66); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Details', fontsize=10)


if __name__ == '__main__':
    fig = plt.figure(figsize=(27, 11.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1.0])
    section(fig.add_subplot(gs[0])); top(fig.add_subplot(gs[1])); details(fig.add_subplot(gs[2]))
    fig.suptitle(f'Optic v1 (sketch for direction): single clear-blue print, upside down; 45° mylar cone Ø18 → Ø80, '
                 f'ridged sleeve + flat-top cap with a 7 mm 45° chamfer, boss + ribs underneath, feet to the 80 mm square screws', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = OUT / 'optic_v1_sketch.png'; fig.savefig(out, dpi=65); print(out)
