"""Fan clip v2 at the fan corner: plan at the flange-gap height and a section along the corner diagonal.

    python designs/sketches/fan_clip_corner_sketch.py   -> out/fan_clip_corner.png

Fan corner as ASSUMED (to check against the real fan): 92 frame, M4 holes at +-41.25, Ø89 bore (venturi wall
between the flanges), a screw boss round each hole, and a rib from the boss diagonally to the frame corner that
starts ~2.45 mm from the screw and runs INWARD toward the fan centre (user, corrected 2026-12-20). Clip: designs/fan_clip.py (head frame).
"""
import math
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from designs import fan_clip as F                                     # noqa: E402

FAN, BORE_R = 92.0, 44.5
SCREW_R = 2.0                    # M4 shank
RIB_START = SCREW_R + 2.45       # from the hole centre
RIB_T = 1.5                      # [A] rib thickness
T = F.T


def main():
    out = Path(__file__).resolve().parents[2] / 'out' / 'fan_clip_corner.png'
    fig, (a, b) = plt.subplots(1, 2, figsize=(17, 8))

    # ── plan at mid-gap ──
    xs = np.arange(26, 52, 0.04); ys = np.arange(30, 56, 0.04); X, Y = np.meshgrid(xs, ys)
    zmid = (F.TAB_Z0 + F.TAB_Z1) / 2
    clip = F.clip_head(X, Y, zmid)
    strap = F.clip_head(X, Y, F.TAB_Z1 + 3.0)                         # strap section just above the tab
    a.contourf(X, Y, strap.astype(float), [0.5, 1.5], colors=['#f4a6a6'])
    a.contourf(X, Y, clip.astype(float), [0.5, 1.5], colors=['#d9534f'])
    a.add_patch(Rectangle((26, 26), FAN / 2 - 26, FAN / 2 - 26, fc='none', ec='#3b7dd8', lw=2))
    th = np.linspace(0, math.pi / 2, 100)
    a.plot(BORE_R * np.cos(th), BORE_R * np.sin(th), color='#3b7dd8', lw=2, label='venturi wall Ø89 (between flanges)')
    d = np.array([1, 1]) / math.sqrt(2); n = np.array([1, -1]) / math.sqrt(2)
    p0 = np.array(T) - RIB_START * d; p1 = np.array(T) - (math.hypot(*T) - BORE_R) * d   # inward, to the venturi
    a.add_patch(Polygon([p0 + n * RIB_T / 2, p1 + n * RIB_T / 2, p1 - n * RIB_T / 2, p0 - n * RIB_T / 2],
                        fc='#3b7dd8', label='rib (assumed)'))
    a.add_patch(Circle(T, SCREW_R, fc='#ffb000', ec='k', label='M4 screw'))
    a.add_patch(Rectangle((26, F.FIN_EDGE), 24, 0.01, ec='k', ls=':'))
    a.axhline(F.FIN_EDGE, color='k', ls=':', lw=1); a.text(27, F.FIN_EDGE + 0.4, 'fin block edge (above the fan)', fontsize=8)
    a.axhline(FAN / 2, color='#3b7dd8', ls='--', lw=1); a.axvline(FAN / 2, color='#3b7dd8', ls='--', lw=1)
    a.text(FAN / 2 + 0.3, 31, 'fan frame edge x 46', rotation=90, fontsize=8, color='#3b7dd8')
    u_face = F.M4_HOLE / 2 + F.RIB_WALL
    f0 = np.array(T) - u_face * d
    a.annotate(f'thinned side: wall {F.RIB_WALL} beyond the hole\nrib starts at {RIB_START:.2f}',
               f0, (27, 33), fontsize=8, arrowprops=dict(arrowstyle='->'))
    a.set_xlim(26, 52); a.set_ylim(30, 56); a.set_aspect('equal'); a.grid(alpha=0.3)
    a.set_title('PLAN at mid flange gap, +x +y corner (looking down from the LED side).\n'
                'Dark red: tab; light red: strap above it', fontsize=10)
    a.legend(loc='lower left', fontsize=8)

    # ── section along the corner diagonal through the screw (s = distance from the fan centre along the diagonal) ──
    s_T = math.hypot(*T)
    s = np.arange(s_T - 14, s_T + 12, 0.04); zz = np.arange(-40, 8, 0.04)
    S, Z = np.meshgrid(s, zz)
    Xs, Ys = S / math.sqrt(2), S / math.sqrt(2)
    sec = F.clip_head(Xs, Ys, Z)
    b.contourf(S, Z, sec.astype(float), [0.5, 1.5], colors=['#d9534f'])
    corner = FAN / 2 * math.sqrt(2)
    fz1 = F.FAN_Z1
    for z0, z1 in ((fz1 - F.FLANGE_T, fz1), (fz1 - F.FLANGE_T - F.GAP - F.FLANGE_T, fz1 - F.FLANGE_T - F.GAP)):
        b.add_patch(Rectangle((s[0], z0), corner - s[0], z1 - z0, fc='#3b7dd8', alpha=0.5, ec='k'))
    gz0, gz1 = fz1 - F.FLANGE_T - F.GAP, fz1 - F.FLANGE_T
    b.add_patch(Rectangle((BORE_R, gz0), s_T - RIB_START - BORE_R, gz1 - gz0, fc='#3b7dd8', alpha=0.85,
                          label='rib'))
    b.add_patch(Rectangle((s[0], gz0), BORE_R - s[0], gz1 - gz0, fc='#3b7dd8', alpha=0.3))
    b.add_patch(Rectangle((s_T - SCREW_R, gz0 - 6), 2 * SCREW_R, gz1 - gz0 + F.FLANGE_T + 6 + F.FLANGE_T + 2,
                          fc='#ffb000', ec='k', alpha=0.8, label='M4 screw'))
    b.add_patch(Rectangle((s[0], F.FAN_Z1), 47.25 * math.sqrt(2) - s[0], 15.3, fc='#cfcfcf',
                          ec='k', label='fin block (as modelled)'))
    b.axvline(s_T, color='k', ls='-.', lw=0.8)
    b.set_xlim(s[0], s[-1]); b.set_ylim(-40, 8); b.set_aspect('equal'); b.grid(alpha=0.3)
    b.set_xlabel('mm along the corner diagonal from the fan centre'); b.set_ylabel('z, mm (0 = copper face)')
    b.set_title('SECTION along the corner diagonal through the screw.\nThe strap is off this plane (it drops at x 33)',
                fontsize=10)
    b.legend(loc='upper left', fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=90); print(out)


if __name__ == '__main__':
    main()
