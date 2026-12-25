"""Sketch of the tray / box joint options (2026-12-24): flat flange, thickened box floor, interlocking ribs."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
T, B, R = "#e69f00", "#5b9bd5", "#d62728"
fig = plt.figure(figsize=(18, 7.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=.32, wspace=.08)


def poly(a, pts, c, **k):
    a.add_patch(Polygon(pts, fc=c, ec="k", lw=1.4, **k))


def end(a, title, thick, ribs):
    """Seen from the pot end, like the user's screenshot. x across, z up."""
    poly(a, [(-2, 0), (61, 0), (61, 4), (26, 4), (26, 7), (-2, 7)], T)
    z0 = 0 if thick else 4
    xl = 61.5
    poly(a, [(26, 4), (xl, 4), (xl, z0), (95, z0), (95, 7), (64, 7), (64, 22), (61.5, 22), (61.5, 7), (26, 7)], B)
    if ribs:
        poly(a, [(26, 0), (95, 0), (95, 4), (26, 4)], B, alpha=.55, hatch="//")
        a.annotate("rib, sits between\nfingers of the tray", (36, 2), (22, -9), fontsize=10, ha="center", arrowprops=dict(arrowstyle="->"))
    a.plot([61.5, 61.5], [0 if ribs else 4, 7], color=R, lw=5, zorder=9)
    a.annotate(f"{7 if ribs else 3} mm deep here", (61.5, 0 if ribs else 4), (66, -8), color=R, fontsize=12, ha="center",
               arrowprops=dict(arrowstyle="->", color=R, lw=2), weight="bold")
    a.text(10, 3.5, "TRAY", ha="center", va="center", fontsize=11, weight="bold")
    a.text(80, 5.5 if not thick else 3.5, "BOX floor", ha="center", va="center", fontsize=11, weight="bold", zorder=10)
    a.text(66, 17, "box wall", fontsize=9)
    a.plot([-6, 99], [0, 0], color="#888", lw=1, ls="--")
    if not thick:
        a.annotate("", (88, 0), (88, 4), arrowprops=dict(arrowstyle="<->", color="k"))
        a.text(90, 1.6, "4 mm step", fontsize=9)
    a.set_xlim(-6, 104); a.set_ylim(-12, 25); a.set_aspect("equal"); a.axis("off"); a.set_title(title, fontsize=12.5)


end(fig.add_subplot(gs[0, 0]), "1. Before: box floor sits higher than the tray", False, False)
end(fig.add_subplot(gs[0, 1]), "2. Box floor thickened down to be flush\n(looks better, but the red line is still 3 mm)", True, False)
end(fig.add_subplot(gs[0, 2]), "3. Thickened + ribs that run ACROSS the red line", True, True)


def cut(a, title, kind):
    """Cut along the red line, looking from the tray toward the box: y across, z up."""
    L = 60
    poly(a, [(0, 0), (L, 0), (L, 4), (0, 4)], T)
    poly(a, [(0, 4), (L, 4), (L, 7), (0, 7)], B)
    if kind:
        half0, half4 = (3.75, 3.75) if kind == "square" else (2.6, 5.6)      # rib half width at the bottom / at the skin
        for c in (7.5, 22.5, 37.5, 52.5):
            poly(a, [(c - half0, 0), (c + half0, 0), (c + half4, 4), (c - half4, 4)], B)
            a.plot([c - half4 + .05, c + half4 - .05], [4, 4], color=B, lw=3)
        w = 15 - 2 * half4
        a.annotate("", (15 - w / 2, 4.05), (15 + w / 2, 4.05), arrowprops=dict(arrowstyle="<->", color=R, lw=2))
        a.annotate(f"printed over air:\n{w:.1f} mm wide", (15, 4.1), (15, 10.5), ha="center", fontsize=10.5, color=R, weight="bold",
                   arrowprops=dict(arrowstyle="->", color=R))
        a.text(37.5, 2, "rib", ha="center", va="center", fontsize=11); a.text(45, 1.6, "tray", ha="center", va="center", fontsize=9)
    else:
        a.text(30, 5.5, "box flange", ha="center", va="center", fontsize=11); a.text(30, 2, "tray", ha="center", va="center", fontsize=11)
    a.set_xlim(-3, 63); a.set_ylim(-3, 14); a.set_aspect("equal"); a.axis("off"); a.set_title(title, fontsize=12.5)


cut(fig.add_subplot(gs[1, 0]), "A. Flat (before): only the thin blue strip\ncrosses the line", None)
cut(fig.add_subplot(gs[1, 1]), "B. Square ribs", "square")
cut(fig.add_subplot(gs[1, 2]), "C. Sloped-side ribs (same idea, tapered)", "slope")
fig.text(.5, .955, "Seen from the pot end, like your screenshot", ha="center", fontsize=15, weight="bold")
fig.text(.5, .455, "Cut straight down the red line, looking from the tray toward the box (short length shown)", ha="center", fontsize=15, weight="bold")
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "light_power_box_joint_sketch.png"), dpi=90, bbox_inches="tight")
