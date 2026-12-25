"""Light power box, option A (2026-12-24): split into TRAY (adapter, finger slot, wire bay) + BOX (electronics), so both
print flat, floor down. Layout numbers come from light_power_box_sketch.py. z = 0 is the tray's underside.

Joint: the box's floor carries a flange (same level, so it prints flat) that lies ON the tray's floor, up to the wire
bay's wall; the tray is
FL thicker everywhere else so the adapter sits level. One adapter M4 passes through both; 4 x M3 besides.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
import light_power_box_sketch as L

FL = L.FLOOR                                 # tray floor under the flange; the box floor starts here
FLX = 26.0                                   # flange's free edge
PLATE = (211.7, 118.4)
W, BX0, BX1, TOP, BOT, STEP = L.WALL, L.BX0, L.BX1, L.TOP, L.BOT, L.STEP
YB = L.AY1 + L.SLOT
WALL_H = L.STACK - L.LID                     # box walls, above the box floor's underside
SL0 = WALL_H - 14.5                          # top of the 45 deg wall (box z)
SLB = SL0 - (STEP - BX0)                     # its foot
box_w, tray_w, length = BX1 - FLX, BX0 - BOT, TOP - BOT   # length: box walls; the prints are TAB longer
TAB = 10.0                                   # tray + flange run past the adapter's pot end for the lower joint screws
M3 = [(33, -7.5), (55, -7.5), (33, 102), (55, 102)]   # below / above the adapter, all reachable with it fitted
TRAY, BOX, CLEAR = "#e69f00", "#0072b2", "#56b4e9"

if __name__ == "__main__":
    assert length + TAB < PLATE[0] - 4 and max(box_w, tray_w) < PLATE[1] - 4
    pack_x, pack_z = L.AD_W / 2 + L.PACK_W / 2, L.FLOOR + L.PACK_WIDE_Z
    pack_gap = min(STEP - pack_x, (pack_z - (SLB + pack_x - BX0)) / 2 ** .5)
    dr_gap = (SLB + (L.DX0 - BX0) - W * 2 ** .5) - (L.FLOOR + L.DR_H + L.FRAME)
    print(f"box {box_w:.1f} x {length + TAB:.1f}, tray {tray_w:.1f} x {length + TAB:.1f}; adapter holes at y {L.AD_HOLE_Y:.1f}; pack to box {pack_gap:.1f}, "
          f"frame to slope {dr_gap:.1f}, opening {BX1 - STEP - 2 * W:.1f} vs driver {L.DR_W:.1f}")
    assert pack_gap > 2 and dr_gap > 1 and BX1 - STEP - 2 * W > L.DR_W + 2

    fig = plt.figure(figsize=(18, 9.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1.15, 1])
    a, s = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1:])
    p1, p2 = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])

    def poly(ax, pts, c, fa=.25, lw=2.2, ls="-", z=2):
        ax.add_patch(Polygon(pts, fc=c, alpha=fa, ec="none", zorder=z))
        ax.add_patch(Polygon(pts, fc="none", ec=c, lw=lw, ls=ls, zorder=z + 1))

    def rect(ax, x, y, w, h, c, t=None, **k):
        poly(ax, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)], c, **k)
        if t:
            ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9, zorder=9)

    def plan(ax, tray=True, box=True, parts=True, dx=0, dy=0, rot=False):
        t = (lambda x, y: (y - BOT + dx, x + dy)) if rot else (lambda x, y: (x, y))
        R = lambda x, y, w, h: [t(x, y), t(x + w, y), t(x + w, y + h), t(x, y + h)]
        if tray:
            poly(ax, R(BOT, BOT - TAB, tray_w, length + TAB), TRAY, .18)
            for r in ((BOT, YB, tray_w, W), (BOT, TOP - W, tray_w, W), (BOT, YB, W, TOP - YB)):
                poly(ax, R(*r), TRAY, .8, 1)
        if box:
            poly(ax, R(FLX, BOT - TAB, BX0 - FLX, YB - .3 - BOT + TAB), BOX, .12, 1.8, "--")
            poly(ax, R(BX0, BOT, BX1 - BX0, length), BOX, .15)
            for r in ((BX0, BOT, W, length), (BX1 - W, BOT, W, length), (BX0, BOT, BX1 - BX0, W),
                      (BX0, TOP - W, BX1 - BX0, W)):
                poly(ax, R(*r), BOX, .8, 1)
        for x, y in M3:
            ax.add_patch(Circle(t(x, y), 1.7, fc="white", ec="k", zorder=8))
        for q in (-1, 1):
            x = L.AD_W / 2 + q * 7 / 16 * L.IN
            if (tray or x > FLX):
                ax.add_patch(Circle(t(x, L.AD_HOLE_Y), 2.2, fc="#d62728", ec="k", zorder=8))

    plan(a)
    rect(a, 0, 0, L.AD_W, L.AD_L, "#777", None, fa=.05, lw=1.5, ls=":")
    a.text(12, 72, "adapter", fontsize=9, color="#555", ha="center")
    a.text(L.ROCKER_X, L.AY1 + 18, "finger slot", ha="center", fontsize=9)
    a.text(28, YB + 13, "TRAY: wire bay", ha="center", fontsize=10, weight="bold")
    a.text(12, 25, "TRAY", ha="center", fontsize=12, weight="bold")
    a.text(43.5, 72, "box flange,\non the tray", ha="center", va="center", fontsize=9, color=BOX)
    rect(a, L.DX0, L.DY0, L.DR_W, L.DR_L, "#8e44ad", "BOX\ndriver + cutoff", fa=.12, lw=1.5)
    rect(a, L.cx - L.BK_L / 2, L.BKY, L.BK_L, L.BK_D, "#555", "buck", fa=.1, lw=1.2)
    rect(a, STEP + W + 2, L.FUY, L.FU_L, L.FU_T, "#555", "fuse", fa=.1, lw=1.2)
    rect(a, L.cx + L.POT_SHIFT - 12.5, 0, 25, L.POT_DEPTH, "#555", "pot", fa=.1, lw=1.2)
    a.plot([STEP, STEP], [BOT, TOP], color=BOX, ls="--", lw=1.2)
    a.text(68, -16, "red = adapter M4 (one goes through both parts)\nwhite = joint M3", ha="center", va="top", fontsize=9)
    a.set_title("Assembled, from above (covers off)")
    a.set_xlim(-10, BX1 + 8); a.set_ylim(-32, TOP + 8)

    # section across adapter + driver, y ~ 46
    z = lambda v: v + FL
    poly(s, [(BOT, 0), (BX0 - .3, 0), (BX0 - .3, FL), (FLX - .3, FL), (FLX - .3, 2 * FL), (BOT, 2 * FL)], TRAY, .6)
    k = W * 2 ** .5
    poly(s, [(FLX, z(0)), (BX1, z(0)), (BX1, z(WALL_H)), (BX1 - W, z(WALL_H)), (BX1 - W, z(FL)), (BX0 + W, z(FL)),
             (BX0 + W, z(SLB + W - k)), (STEP + W, z(SL0 + W - k)), (STEP + W, z(WALL_H)), (STEP, z(WALL_H)),
             (STEP, z(SL0)), (BX0, z(SLB)), (BX0, z(FL)), (FLX, z(FL))], BOX, .6)
    rect(s, STEP, z(WALL_H), BX1 - STEP, L.LID, CLEAR, None, fa=.4)
    s.text((STEP + BX1) / 2, z(WALL_H) + 6, "clear flat cover", ha="center", fontsize=9)
    rect(s, 0, z(L.FLOOR), L.AD_W, L.AD_H, "#777", "adapter", fa=.12)
    rect(s, 0, z(L.FLOOR + L.AD_H), L.AD_W, L.PACK_WIDE_Z - L.AD_H, "#777", None, fa=.05, ls="--")
    rect(s, L.AD_W / 2 - L.PACK_W / 2, z(pack_z), L.PACK_W, 26, "#777", "battery (continues up)", fa=.05, ls="--")
    d = z(L.FLOOR)
    rect(s, L.DX0, d, L.DR_W, L.DR_H, "#8e44ad", "driver", fa=.15)
    rect(s, L.DX0 - 4, d + L.DR_H, BX1 - W - 1.5 - L.DX0 + 4, L.FRAME, "#2ca02c", fa=.5, lw=1)
    rect(s, BX0 + W, d + L.DR_H + L.FRAME, 6.5, 2, BOX, fa=.6, lw=1)
    rect(s, L.DX0 + L.DR_W + 1.5, d, 7, L.DR_H, "#2ca02c", fa=.25, lw=1)
    rect(s, L.cc - L.CO_W / 2, d + L.DR_H + L.FRAME + L.STANDOFF, L.CO_W, L.CO_H, "#555", "cutoff", fa=.1)
    x = L.AD_W / 2 + 7 / 16 * L.IN
    s.plot([x, x], [-6, z(L.FLOOR) + 8], color="#d62728", lw=3, zorder=9)
    s.plot([x - 7 / 8 * L.IN] * 2, [-6, z(L.FLOOR) + 8], color="#d62728", lw=3, zorder=9)
    s.annotate("45° wall: clears the battery,\nprints without supports", (70, z(SLB + 9)), (152, 62), fontsize=9, ha="left",
               va="center", arrowprops=dict(arrowstyle="->"))
    s.annotate("green clamp frame: hooks under\na ledge here, screws at right", (71, d + L.DR_H + 2), (152, 40), fontsize=9,
               ha="left", va="center", arrowprops=dict(arrowstyle="->"))
    s.annotate("flange lies on the tray;\nbox sits 3 mm above\nthe tray's underside", (52, 4.5), (152, 12), fontsize=9, ha="left",
               va="center", arrowprops=dict(arrowstyle="->"))
    s.set_title("Section across the adapter and driver")
    s.set_xlim(-18, 215); s.set_ylim(-9, 74)

    for ax, tr, name, w, x0 in ((p1, True, "Print 1: tray", tray_w, BOT), (p2, False, "Print 2: box", box_w, FLX)):
        ax.add_patch(Rectangle((0, 0), *PLATE, fc="#fafafa", ec="k", lw=2))
        plan(ax, tr, not tr, dx=(PLATE[0] - length + TAB) / 2, dy=(PLATE[1] - w) / 2 - x0, rot=True)
        ax.set_title(f"{name}, {w:.0f} x {length + TAB:.0f} on the {PLATE[0]:.0f} x {PLATE[1]:.0f} plate")
        ax.set_xlim(-5, PLATE[0] + 5); ax.set_ylim(-5, PLATE[1] + 5)
    for ax in (a, s, p1, p2):
        ax.set_aspect("equal"); ax.grid(alpha=.15); ax.set_xlabel("mm")
    fig.suptitle("Light power box, option A: tray (orange) + box (blue), both print flat", fontsize=15)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "light_power_box_split_sketch.png")
    fig.savefig(out, dpi=100)
    print(out)
