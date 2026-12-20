"""1:1 cutting template for the mylar on optic v1's cone underside (designs/light_optic_v1.py), 2026-12-20.

The cone underside is 45 deg off the axis from r = R_IN (the Ø18 hole) to r = R_OUT (where it meets the shell's
chamfer, ~37). A cone of half-angle a unrolls into a ring sector: slant radius = r / sin(a), sector angle =
360 * sin(a). One straight edge gets a GLUE mm overlap tab. The vents and the cable slot are covered by the mylar,
so there are no cut-outs; the cable runs under the mylar (patch it around the cable).
Letter page at exact scale: print at 100 % / "actual size" and check the 50 mm square.

    python mylar_cone_template.py -> light_head_renders/mylar_cone_template.pdf
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

OUT = Path(__file__).resolve().parent / 'light_head_renders'
ALPHA = 45.0                     # cone half-angle off the axis
R_IN, R_OUT = 9.5, 36.5          # underside radii: 0.5 in from the Ø18 hole edge and from the chamfer join (~37)
GLUE = 6.0                       # overlap tab width (mm, along the outer arc)
PAGE = (215.9, 279.4)            # Letter, mm


def main():
    s = math.sin(math.radians(ALPHA))
    rs_in, rs_out = R_IN / s, R_OUT / s
    sweep = 360.0 * s
    tab = math.degrees(GLUE / rs_out)
    fig = plt.figure(figsize=(PAGE[0] / 25.4, PAGE[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, PAGE[0]); ax.set_ylim(0, PAGE[1]); ax.axis('off')
    cx, cy = PAGE[0] / 2, 150.0

    def arc(r, a0, a1, n=400):
        return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
                 cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]

    a0 = 90 - sweep / 2                                         # opening centred at the bottom
    body = arc(rs_out, a0, a0 + sweep) + arc(rs_in, a0 + sweep, a0)
    ax.add_patch(Polygon(body, closed=True, fill=False, lw=0.6, ec='k'))
    tab_pts = arc(rs_out, a0 - tab, a0) + arc(rs_in, a0, a0 - math.degrees(GLUE / rs_in))
    ax.add_patch(Polygon(tab_pts, closed=True, fill=True, fc='#dddddd', ec='k', lw=0.4, ls='--'))
    ax.plot([cx - 1.5, cx + 1.5], [cy, cy], 'k', lw=0.3); ax.plot([cx, cx], [cy - 1.5, cy + 1.5], 'k', lw=0.3)
    mid = math.radians(a0 - tab / 2)
    ax.text(cx + (rs_in + rs_out) / 2 * math.cos(mid), cy + (rs_in + rs_out) / 2 * math.sin(mid), 'glue',
            fontsize=6, ha='center', va='center', rotation=math.degrees(mid) - 90)
    ax.text(cx, cy + rs_out + 6, 'Optic v1: mylar for the cone underside (shiny side out = toward the LED)',
            ha='center', fontsize=9)
    ax.text(cx, 72, f'45° cone, underside r {R_IN}–{R_OUT} mm → slant radii {rs_in:.1f} / {rs_out:.1f} mm, '
                    f'sector {sweep:.1f}° + {GLUE:.0f} mm glue tab (grey).\n'
                    'Cut on the solid line; the tab goes under the other edge. Covers the vents and the cable slot '
                    '(patch around the cable).\nPrint at 100 % / actual size. The square must measure 50.0 mm.',
            ha='center', va='bottom', fontsize=7)
    ax.add_patch(Rectangle((15, 15), 50, 50, fill=False, lw=0.6))
    ax.text(40, 40, '50 × 50 mm\ncheck', ha='center', va='center', fontsize=7)
    for x in range(0, 101, 10):                                 # 100 mm ruler
        ax.plot([100 + x, 100 + x], [15, 18 if x % 50 else 21], 'k', lw=0.4)
    ax.plot([100, 200], [15, 15], 'k', lw=0.4); ax.text(150, 22, '100 mm', ha='center', fontsize=7)
    OUT.mkdir(exist_ok=True)
    out = OUT / 'mylar_cone_template.pdf'; fig.savefig(out); print(out)


if __name__ == '__main__':
    main()
