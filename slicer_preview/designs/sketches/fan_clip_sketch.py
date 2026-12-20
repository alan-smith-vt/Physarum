"""Zig-zag fan clip: holds the 92 mm fan to the AXP90 head now that the fan's screw holes carry the LED posts.

    python designs/sketches/fan_clip_sketch.py   -> out/fan_clip_sketch.png (dimensioned drawing to check)

Head frame (from light_head_stack_render.py): copper contact face z = 0, LED up, cooler and fan below.
One clip per corner (4, mirrored). Path: pad on the backplate's open AM4 arm hole (top face) -> out past the
fin block / heat-pipe bends -> down outside the cooler -> tab that slides between the fan's two flanges at the
corner, through which the LED post's M4 screw passes.

Sources: [R] light_head_stack_render.py (Thermalright blueprint, photos, user measures); [U] user;
[A] assumption to check.
"""
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch

# ── cooler [R] ──
FIN_X, FIN_YB = 95.0, 94.5          # fin block incl. heat-pipe bends (bends on the +-y faces)
FIN_Z0, FIN_Z1 = -5.7, -21.0
FLANGE_GAP, FLANGE_T = 8.4, 3.0                  # [U] clear between the flanges; flanges 3 thick
FAN, FAN_T, FAN_HOLE = 92.0, 2 * 3.0 + 8.4, 82.5    # 14.4 from the user's flange + gap
FAN_Z1 = FIN_Z1; FAN_Z0 = FAN_Z1 - FAN_T          # -21 .. -36
GAP_Z1 = FAN_Z1 - FLANGE_T; GAP_Z0 = GAP_Z1 - FLANGE_GAP
BP_Z1 = 3.8 + 1.6                                 # backplate (CPU plate) top: glass top 3.8 + 1.6 thick [U]
AM4 = (28.0, FAN_HOLE / 2 + 3.0)                  # x: photo vs the 78 mm studs ~56 c-c; y: ~3 outside the fan hole [U, eyeballed]. open holes = AM4 arm holes, +-27 x +-45
AM4_HOLE = 4.0                                    # [R] r 2.0
STUD = 39.0                                       # optic feet on the tabs (+-39, +-39), pad Ø12
PIPE_X = (32.1, 12.1)                             # heat-pipe bends near the +-y faces

# ── clip [A], all to check ──
BP_Z0 = 3.8                         # CPU-plate underside
PAD_D, PAD_T = 10.0, 4.5            # UNDER the arm (between the arm and the fins), M3 down from the top
NUT, NUT_T = 5.3 + 0.3, 2.6         # [U] square nut 5.3 + clearance; pocket depth for a ~2.4 nut, slot opens sideways
PAD_HOLE = 3.4
STRAP_W, STRAP_T = 8.0, 3.0         # strap section
Y_STRAP = FIN_YB / 2 + 1.0 + STRAP_T / 2          # strap centre: 1.0 clear of the fin block -> 50.25
X_DROP = 34.0                       # where the strap drops (between the pad x and the fan hole x)
TAB_T = FLANGE_GAP - 0.4            # 8.0: slides in, 0.2 a side
TAB_W, TAB_HOLE = 10.0, 4.5         # M4 post screw through
TAB_Z = (GAP_Z0 + GAP_Z1) / 2
H = FAN_HOLE / 2                    # 41.25

path = [  # strap centreline, (x, y, z)
    (AM4[0], AM4[1], BP_Z0 - PAD_T / 2),
    (X_DROP, Y_STRAP, BP_Z0 - PAD_T / 2),
    (X_DROP, Y_STRAP, TAB_Z),
    (H, H, TAB_Z),
]


def seg_len(a, b):
    return math.dist(a, b)


def main():
    out = Path(__file__).resolve().parents[2] / 'out' / 'fan_clip_sketch.png'
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 8.5), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    clip = '#d9534f'

    # ── plan (looking down, LED side up), one quadrant ──
    ax = ax1
    ax.add_patch(Rectangle((-FIN_X / 2, -FIN_YB / 2), FIN_X, FIN_YB, fc='#cfcfcf', ec='k', lw=0.8, label='fin block + pipe bends 95 x 94.5'))
    ax.add_patch(Rectangle((-FAN / 2, -FAN / 2), FAN, FAN, fc='none', ec='#3b7dd8', lw=1.5, ls='--', label='fan 92 (below)'))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Circle((sx * H, sy * H), 2.2, fc='#3b7dd8'))
            ax.add_patch(Circle((sx * STUD, sy * STUD), 6.0, fc='none', ec='#2a9d8f', lw=1))
            ax.add_patch(Circle((sx * AM4[0], sy * AM4[1]), AM4_HOLE / 2, fc='k'))
    xs = [p[0] for p in path]; ys = [p[1] for p in path]
    ax.plot(xs[:2], ys[:2], color=clip, lw=STRAP_W * 1.4, solid_capstyle='round', alpha=0.85)
    ax.plot(xs[2:], ys[2:], color=clip, lw=TAB_W * 1.4, solid_capstyle='round', alpha=0.5)
    ax.add_patch(Circle(AM4, PAD_D / 2, fc=clip, alpha=0.85))
    ax.add_patch(Circle(AM4, PAD_HOLE / 2, fc='w'))
    ax.add_patch(Circle((H, H), TAB_HOLE / 2, fc='w', ec=clip))
    ax.plot(X_DROP, Y_STRAP, 's', color='k', ms=6)
    ax.annotate(f'AM4 hole ({AM4[0]:.0f}, {AM4[1]:.0f})  [check]', AM4, (2, 58), fontsize=8, arrowprops=dict(arrowstyle='->'))
    ax.annotate(f'drop at ({X_DROP:.0f}, {Y_STRAP:.1f})\n{Y_STRAP - STRAP_T / 2 - FIN_YB / 2:.1f} clear of the fin block',
                (X_DROP, Y_STRAP), (38, 60), fontsize=8, arrowprops=dict(arrowstyle='->'))
    ax.annotate(f'fan hole ({H}, {H}), M4 post screw\nthrough the tab', (H, H), (52, 30), fontsize=8, arrowprops=dict(arrowstyle='->'))
    ax.annotate('optic foot pads Ø12 on the tabs (±39)', (STUD - 4, STUD - 4), (-5, 20), fontsize=8, color='#2a9d8f',
                arrowprops=dict(arrowstyle='->', color='#2a9d8f'))
    d = math.dist((AM4[0], AM4[1]), (STUD, STUD)) - PAD_D / 2 - 6
    ax.text(-3, 2, f'pad to optic foot: {d:.1f} mm clear', fontsize=8)
    ax.set_xlim(-5, 70); ax.set_ylim(-5, 70); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title('PLAN, +x +y corner (looking down at the LED side). x along the 95 fin length', fontsize=10)
    ax.legend(loc='lower left', fontsize=7)

    # ── side elevation looking along -x (y horizontal, z up) ──
    ax = ax2
    ax.add_patch(Rectangle((0, FIN_Z1), FIN_YB / 2, FIN_Z0 - FIN_Z1, fc='#cfcfcf', ec='k', lw=0.8))
    ax.add_patch(Rectangle((0, FAN_Z0), FAN / 2, FLANGE_T, fc='#3b7dd8', alpha=0.5, ec='k'))
    ax.add_patch(Rectangle((0, GAP_Z1), FAN / 2, FLANGE_T, fc='#3b7dd8', alpha=0.5, ec='k'))
    ax.add_patch(Rectangle((0, -5.7), 34.5, BP_Z1 + 5.7, fc='none', ec='#888', ls=':'))
    ax.text(1, 1, f'copper base, LED, glass,\nCPU plate (z 0 .. {BP_Z1:.1f})', fontsize=7, color='#555')
    ax.add_patch(Rectangle((AM4[1] - 4, BP_Z1 - 1.6), 8, 1.6, fc='#222'))
    ax.text(AM4[1] - 14, BP_Z1 - 7, 'CPU plate arm 1.6', fontsize=7)
    # clip in this view
    ax.add_patch(Rectangle((AM4[1] - PAD_D / 2, BP_Z0 - PAD_T), Y_STRAP - AM4[1] + PAD_D / 2 + STRAP_T / 2, PAD_T, fc=clip, alpha=0.85))
    ax.add_patch(Rectangle((AM4[1] - NUT / 2, BP_Z0 - 0.8 - NUT_T), NUT / 2 + 8, NUT_T, fc='w', ec='k', lw=0.6))
    ax.text(Y_STRAP + 3, BP_Z0 - PAD_T, f'M3 square nut pocket {NUT:.1f} x {NUT_T}, slides in from the side', fontsize=7)
    ax.add_patch(Rectangle((Y_STRAP - STRAP_T / 2, TAB_Z - TAB_T / 2), STRAP_T, BP_Z0 - (TAB_Z - TAB_T / 2), fc=clip, alpha=0.85))
    ax.add_patch(Rectangle((H - TAB_W / 2, TAB_Z - TAB_T / 2), Y_STRAP - H + TAB_W / 2, TAB_T, fc=clip, alpha=0.6))
    ax.plot([H, H], [FAN_Z0 - 4, BP_Z1 + 4], 'k-.', lw=0.8)
    ax.text(H + 0.5, FAN_Z0 - 4, 'post screw axis', fontsize=7)
    # dims
    def vdim(x, z0, z1, txt):
        ax.annotate('', (x, z0), (x, z1), arrowprops=dict(arrowstyle='<->', lw=0.8))
        ax.text(x + 0.8, (z0 + z1) / 2, txt, fontsize=8, va='center')
    vdim(60, TAB_Z - TAB_T / 2, BP_Z0, f'{BP_Z0 - TAB_Z + TAB_T / 2:.1f} overall')
    vdim(56, GAP_Z0, GAP_Z1, f'gap {FLANGE_GAP}\ntab {TAB_T:.1f}')
    vdim(-4, FAN_Z0, FAN_Z1, f'fan {FAN_T:.0f}')
    vdim(-4, FIN_Z1, FIN_Z0, 'fins')
    ax.text(Y_STRAP + 3, BP_Z1 + 1, f'pad {PAD_T} thick UNDER the arm (z {BP_Z0 - PAD_T:.1f} .. {BP_Z0}); M3 from the top', fontsize=8)
    ax.text(H - 6, TAB_Z - 9, f'tab {TAB_W:.0f} wide, Ø{TAB_HOLE} hole', fontsize=8)
    ax.set_xlim(-10, 75); ax.set_ylim(-42, 15); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_xlabel('y, mm (out from the centre)'); ax.set_ylabel('z, mm (0 = copper face)')
    ax.set_title(f'SIDE, looking along x. Strap {STRAP_W:.0f} x {STRAP_T:.0f}, {Y_STRAP - STRAP_T / 2 - FIN_YB / 2:.1f} clear of the fins', fontsize=10)

    # ── 3D ──
    ax3.remove()
    ax = fig.add_subplot(1, 3, 3, projection='3d')
    P = np.array(path)
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = P * [sx, sy, 1]
            ax.plot(q[:, 0], q[:, 1], q[:, 2], color=clip, lw=4)
    for z, c in ((FIN_Z0, '#999'), (FIN_Z1, '#999'), (FAN_Z0, '#3b7dd8')):
        bx, by = (FIN_X / 2, FIN_YB / 2) if c == '#999' else (FAN / 2, FAN / 2)
        ax.plot([-bx, bx, bx, -bx, -bx], [-by, -by, by, by, -by], [z] * 5, color=c)
    ax.set_box_aspect((1, 1, 0.5)); ax.view_init(22, -60)
    ax.set_title('All 4 clips (centrelines) round the cooler', fontsize=10)

    L = sum(seg_len(a, b) for a, b in zip(path, path[1:]))
    fig.suptitle(f'Fan clip v0: ASSUMED numbers marked [check]. Strap path {L:.0f} mm. '
                 f'Open holes = CPU-plate arm holes (±{AM4[0]:.0f}, ±{AM4[1]:.0f}); fan holes ±{H}.', fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out, f'strap {L:.1f} mm, overall height {BP_Z0 - TAB_Z + TAB_T / 2:.1f}, pad bottom to fins {BP_Z0 - PAD_T - FIN_Z0:.1f}')


if __name__ == '__main__':
    main()
