"""Sketch (2026-12-24): full-depth tray finger roots, so the tray doesn't snap where the box no longer does."""
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from designs import light_power_box as P                         # noqa: E402
T, B, R = "#e69f00", "#5b9bd5", "#d62728"
XS = 44.0                                                        # the box's skin starts here instead of at the root
F, X0, FL, ZF, c = P.FLX, P.X0, P.FL, P.ZF, P.RIB_CLR
S_now = 5 * ((2 * (4.5 - c) + 2 * (1.5 - c)) / 2) * FL ** 2 / 6 + 2 * ((2 * (5 - c) + 2 * (4 - c)) / 2) * FL ** 2 / 6
S_new = 5 * 2 * (4.5 - c) * ZF ** 2 / 6 + 2 * ((2 * (5 - c) + 2 * (4 - c)) / 2) * FL ** 2 / 6
print(f"tray root section modulus: now {S_now:.0f}, new {S_new:.0f} mm3 = x{S_new / S_now:.1f}; first flat 3 mm flange {129.2 * 9 / 6:.0f}")
fig = plt.figure(figsize=(17, 10.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.75], hspace=.22, wspace=.08)


def poly(a, pts, col, **k):
    a.add_patch(Polygon(pts, fc=col, ec="k", lw=1.3, **k))


def side(a, new, title):
    if new:
        poly(a, [(-2, 0), (X0 - .7, 0), (X0 - .7, 3.5), (XS - .7, 3.5), (XS - .7, 7), (-2, 7)], T)
        poly(a, [(XS, 7), (XS, 4), (X0, 4), (X0, 0), (90, 0), (90, 7), (X0 + 2.5, 7), (X0 + 2.5, 16), (X0, 16), (X0, 7)], B)
    else:
        poly(a, [(-2, 0), (X0 - .7, 0), (X0 - .7, 3.5), (F - .7, 3.5), (F - .7, 7), (-2, 7)], T)
        poly(a, [(F, 7), (F, 4), (X0, 4), (X0, 0), (90, 0), (90, 7), (X0 + 2.5, 7), (X0 + 2.5, 16), (X0, 16), (X0, 7)], B)
    d = 7 if new else 3.5
    a.plot([F - .7] * 2, [0, d], color=R, lw=5, zorder=9)
    a.annotate(f"your line: {'7' if new else '~4'} mm deep", (F - .7, 0), (F - 4, -6), color=R, fontsize=13, weight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=R, lw=2))
    a.text(9, 3.5, "TRAY", ha="center", va="center", fontsize=12, weight="bold"); a.text(78, 3.5, "BOX", ha="center", va="center", fontsize=12, weight="bold")
    a.text((XS if new else F) / 2 + X0 / 2, 5.5, "box skin", ha="center", va="center", fontsize=10)
    a.set_xlim(-4, 92); a.set_ylim(-9, 18); a.set_aspect("equal"); a.axis("off"); a.set_title(title, fontsize=13.5)


def plan(a, new):
    y0, y1 = P.Y0, P.YB
    poly(a, [(-2.5, y0), (F - .7, y0), (F - .7, y1), (-2.5, y1)], T)
    poly(a, [(F, y0), (90, y0), (90, y1), (F, y1)], B)
    for q, b, t in P.GROOVES:
        if new:
            poly(a, [(F - .7, q - b + c), (XS - .7, q - b + c), (XS - .7, q + b - c), (F - .7, q + b - c)], T)
        a.add_patch(Polygon([(XS - .7 if new else F, q - b + c), (X0 - .7, q - b + c), (X0 - .7, q + b - c), (XS - .7 if new else F, q + b - c)], fc="none", ec="#704c00", lw=1, ls="--"))
        a.plot([F - .7] * 2, [q - b + c, q + b - c], color=R, lw=4, zorder=9)
    for q, b, t in P.LANDS:
        a.add_patch(Polygon([(F, q - b + c), (X0 - .7, q - b + c), (X0 - .7, q + b - c), (F, q + b - c)], fc="none", ec="#704c00", lw=1, ls="--"))
        a.plot([F - .7] * 2, [q - b + c, q + b - c], color=R, lw=4, zorder=9)
    a.plot(*zip(*P.JOINTS), "o", color="k", ms=7); a.plot(*zip(*P.AD_HOLES), "o", color="w", mec="k", ms=10)
    a.plot([X0, X0], [y0, y1], color="k", lw=2)
    a.text(X0 + 14, 60, "box floor", ha="center", fontsize=11, rotation=90, va="center")
    a.set_xlim(-6, 92); a.set_ylim(y0 - 4, y1 + 4); a.set_aspect("equal"); a.axis("off")


side(fig.add_subplot(gs[0, 0]), False, "NOW: cut along one finger")
side(fig.add_subplot(gs[0, 1]), True, "PROPOSED: finger is full depth for its first 18 mm")
a = fig.add_subplot(gs[1, 0]); plan(a, False); a.set_title("From above: fingers hidden under the box's skin (dashed)", fontsize=12.5)
a = fig.add_subplot(gs[1, 1]); plan(a, True); a.set_title("From above: fingers come up through slots in the skin", fontsize=12.5)
fig.text(.5, .075, "red = where the tray would snap    black dots = joint M3    white dots = adapter M4", ha="center", fontsize=12)
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "light_power_box_scarf_sketch.png"), dpi=80, bbox_inches="tight")
