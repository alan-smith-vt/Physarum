"""Light power box, layout v0 (2026-12-24): plan view + section, to scale, mm. Not a print design.

User measurements: pack 3.4 in wide; adapter 2.4 in x 87 mm, 30 deep, 2 x M4 7/8 in apart; driver 2.1 x 3 in x 22.5; cutoff 17 deep, holes
35 x 50 M3; buck 13 deep, 2 diagonal M3 (30 x 16.5?); pot 13.4 deep + nub to 15, thread 0.34 in dia x 10 long, then
10 of 5.8 shaft. Cutoff 57 x 42, pot body 25 dia, fuse holder 16 thick. From photos: buck outline, pack position, rocker, wires.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

IN = 25.4
AD_W, AD_L, AD_H = 2.4 * IN, 87.0, 30.0      # length re-measured 87 (was 3.6 in)
# holes: 45 from the rocker edge, 40 from the pot edge (user). 85 of 87, so read as centre distances with the 2 mm
# split: centre 41 up from the pot edge. Print as slots, +-1.5 along y.
AD_HOLE_Y = 40.0 + (AD_L - 85.0) / 2
DR_W, DR_L, DR_H = 2.1 * IN, 3.0 * IN, 22.5
CO_W, CO_L, CO_H = 42.0, 57.0, 17.0          # measured
BK_L, BK_D, BK_W = 45.0, 13.0, 21.0          # outline from a photo
POT_D, POT_DEPTH = 25.0, 13.4
PACK_W = 3.4 * IN                            # 86.4, measured (8 Ah): 12.7 overhang each side
# read off the user's side photo, scaled on the adapter length (+-3 or so, perspective):
PACK_TOP_OVER, PACK_BOT_OVER = 13.0, 52.0    # past the wire end / the release end
PACK_WIDE_Z, PACK_TOP_Z = 35.0, 103.0        # above the adapter's base: underside of the wide body, top of the pack
# wire end, from the user's end-on photo (MIRRORED selfie shot; sides cross-checked with the bench photo), scaled on 61 mm:
ROCKER_X, ROCKER_W, ROCKER_Z = 27.7, 23.0, (2.4, 19.0)   # centre, width, bottom/top above the adapter base
RED_X, BLK_X, WIRE_Z, WIRE_D = 11.0, 45.6, 6.0, 4.5      # 12 AWG exits, either side of the rocker
BAY_H = 25.0                                 # fuse bay lid top above the box bottom: low, so a finger comes in over it
# fuse holder, from the user's photo beside the calipers (6.5 px/mm): 50 along the wire with boots, 40 across base + cap;
# 16 thick (user). Stands on edge, cap up, in the full-height corner: ~100 mm of 12 AWG between the adapter and it.
FU_L, FU_H, FU_T = 50.0, 40.0, 16.0
SLOT = 30.0                                  # finger slot for the rocker at the adapter's wire end (17 open past the pack)
BAY = 28.4                                   # wire bay, inside (keeps the box 153 long)
POT_SHIFT = 15.0                             # knob away from the release
WALL, FLOOR, LID = 2.5, 3.0, 2.5
FRAME, STANDOFF, AIR = 3.0, 3.0, 3.0

SIDE = 10.0                                  # wire / clamp-post channel each side of the driver
END = 16.0                                   # wire space at the driver's ends
GAP = 0.5 * IN                                # adapter to driver (user): driver + frame sit UNDER the pack's overhang
BX0 = AD_W + 0.5                             # low bay wall
STEP = AD_W + (PACK_W - AD_W) / 2 + 3.0      # lid steps up to full height here, 3 clear of the pack
CO_SHIFT = 3.0                               # cutoff shifted away from the pack on its frame
IX0 = BX0 + WALL
DX0 = AD_W + GAP
IX1 = DX0 + DR_W + SIDE
BX1 = IX1 + WALL
DY0 = POT_DEPTH + END
DY1 = DY0 + DR_L
IY1 = AD_L + SLOT + WALL + BAY
BKY = DY1 + 6
FUY = IY1 - 1 - FU_T
TOP, BOT = IY1 + WALL, -WALL
STACK = FLOOR + DR_H + FRAME + STANDOFF + CO_H + AIR + LID
cx = DX0 + DR_W / 2
cc = cx + CO_SHIFT
LOW = FLOOR + DR_H + FRAME + 0.5             # underside of the low lid
LOW_T = 2.0
AY0 = 0.0
AY1 = AY0 + AD_L

if __name__ == "__main__":
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1])
    a, s, e = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    def box(ax, x, y, w, h, c, t=None, ls="-", fa=.14, ty=None, fs=9):
        ax.add_patch(Rectangle((x, y), w, h, fc=c, alpha=fa, ec="none"))
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=c, lw=1.8, ls=ls))
        if t:
            ax.text(x + w / 2, y + h / 2 if ty is None else ty, t, ha="center", va="center", fontsize=fs, color="#222")

    def dim(ax, p, q, t, off=(0, 0)):
        ax.annotate("", p, q, arrowprops=dict(arrowstyle="<->", color="#555", lw=1))
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], t, ha="center", va="center", fontsize=9,
                color="#333", bbox=dict(fc="white", ec="none", pad=1))

    # plan
    a.add_patch(Polygon([(-WALL, BOT), (BX1, BOT), (BX1, TOP), (-WALL, TOP)], fc="#f3f3f3", ec="#888", lw=1.5))
    a.add_patch(Polygon([(-WALL, AY1 + SLOT), (BX0, AY1 + SLOT), (BX0, BOT), (BX1, BOT), (BX1, TOP), (-WALL, TOP)],
                        fc="none", ec="black", lw=3))
    box(a, AD_W / 2 - PACK_W / 2, AY0 - PACK_BOT_OVER, PACK_W, AD_L + PACK_BOT_OVER + PACK_TOP_OVER, "#999", None, "--", .06)
    a.text(AD_W / 2, -30, "release at this end\npack 86.4 wide, slides on from below", ha="center", fontsize=9, color="#555")
    box(a, 0, AY0, AD_W, AD_L, "#e69f00", "ADAPTER\nopen top\n61 x 87", ty=70)
    for sx in (-1, 1):
        a.add_patch(Circle((AD_W / 2 + sx * 7 / 16 * IN, AY0 + AD_HOLE_Y), 2.2, fc="white", ec="k"))
    a.text(AD_W / 2, AY0 + AD_HOLE_Y - 8, "2 x M4, 22.2 apart\n(through to belt plate)", ha="center", va="center", fontsize=8)
    fx = STEP + WALL + 2
    box(a, fx, FUY, FU_L, FU_T, "#d62728", "FUSE on edge, cap up\n50 x 40 tall x 16", "--", fs=8)
    for x, c, y in ((RED_X, "#d62728", FUY + FU_T / 2), (BLK_X, "k", FUY + 2)):
        a.plot([x, x, x + 10, fx], [AY1 + SLOT + WALL, y - 10, y, y], color=c, lw=6, alpha=.5, solid_capstyle="butt")
    a.text(26, IY1 - 3, "12 AWG bends", ha="center", va="center", fontsize=8)
    box(a, ROCKER_X - ROCKER_W / 2, AY1, ROCKER_W, 3, "k", fa=.8)
    for x, c in ((RED_X, "#d62728"), (BLK_X, "k")):
        a.plot([x, x], [AY1, AY1 + SLOT + WALL], color=c, lw=6, alpha=.8, solid_capstyle="butt")
    a.text(ROCKER_X, AY1 + PACK_TOP_OVER + 8, "rocker\nfinger slot", ha="center", va="center", fontsize=8, color="#a00")
    box(a, DX0, DY0, DR_W, DR_L, "#8e44ad")
    a.text(cx, DY0 + 4.5, "DRIVER 53.3 x 76.2 (under)", ha="center", va="center", fontsize=8)
    cy = DY0 + DR_L / 2
    box(a, cc - CO_W / 2, cy - CO_L / 2, CO_W, CO_L, "#1f77b4", "CUTOFF\non clamp frame", "--")
    for sx in (-1, 1):
        for sy in (-1, 1):
            a.add_patch(Circle((cc + sx * 17.5, cy + sy * 25), 1.6, fc="white", ec="k"))
            a.add_patch(Circle((cx + sx * (DR_W / 2 + 5), cy + sy * 25), 3.6, fc="#2ca02c", ec="k", alpha=.6))
    box(a, cx - BK_L / 2, BKY, BK_L, BK_D, "#1f77b4", "BUCK on edge", "--")
    box(a, cx + POT_SHIFT - POT_D / 2, 0, POT_D, POT_DEPTH, "#e83e8c", "POT", "--")
    box(a, cx + POT_SHIFT - 4.3, -10, 8.6, 10, "#e83e8c")
    box(a, cx + POT_SHIFT - 2.9, -20, 5.8, 10, "#e83e8c")
    a.text(cx + POT_SHIFT + 8, -14, "knob outside,\nbottom edge", fontsize=8, va="center")
    a.text(cx, (POT_DEPTH + DY0) / 2, "wires: driver input, DIM", ha="center", va="center", fontsize=8, color="#a00")
    a.text(cx, (DY1 + BKY) / 2, "", ha="center", va="center", fontsize=8, color="#a00")
    dim(a, (-WALL, TOP + 7), (BX1, TOP + 7), f"{BX1 + WALL:.0f}")
    dim(a, (BX1 + 7, BOT), (BX1 + 7, TOP), f"{TOP - BOT:.0f}")
    a.text(BX1 + 2, cy + 30, "green = clamp-\nframe posts", fontsize=8, color="#2ca02c", va="center")
    a.set_title("Plan (lid off)")
    a.set_xlim(-20, BX1 + 30); a.set_ylim(-56, TOP + 14)

    a.plot([STEP, STEP], [BOT, AY1 + SLOT], "k--", lw=1.5)
    a.text(STEP + 1, 8, "lid step", rotation=90, fontsize=8, va="center")

    # section across the adapter and the driver
    box(s, -WALL, 0, BX1 + WALL, FLOOR, "#444", fa=.5)
    box(s, 0, FLOOR, AD_W, AD_H, "#e69f00", "ADAPTER\n30")
    box(s, AD_W / 2 - PACK_W / 2, FLOOR + PACK_WIDE_Z, PACK_W, PACK_TOP_Z - PACK_WIDE_Z, "#999", "PACK 86.4 wide\n(heights from photo)", "--", .1)
    box(s, 0, FLOOR + AD_H, AD_W, PACK_WIDE_Z - AD_H, "#999", None, "--", .1)
    box(s, BX0, FLOOR, WALL, LOW - FLOOR, "#444", fa=.5)
    box(s, IX1, FLOOR, WALL, STACK - FLOOR - LID, "#444", fa=.5)
    box(s, BX0, LOW, STEP + WALL - BX0, LOW_T, "#444", fa=.5)
    box(s, STEP, LOW + LOW_T, WALL, STACK - LID - LOW - LOW_T, "#444", fa=.5)
    box(s, STEP, STACK - LID, BX1 - STEP, LID, "#444", fa=.5)
    z = FLOOR
    box(s, DX0, z, DR_W, DR_H, "#8e44ad", "DRIVER 22.5"); z += DR_H
    box(s, DX0 - 9, z, DR_W + 18, FRAME, "#2ca02c", fa=.5)
    for x in (DX0 - 8.5, DX0 + DR_W + 1.5):
        box(s, x, FLOOR, 7, DR_H, "#2ca02c", fa=.3)
    z += FRAME + STANDOFF
    box(s, cc - CO_W / 2, z, CO_W, CO_H, "#1f77b4", "CUTOFF 17", "--")
    dim(s, (BX1 + 6, 0), (BX1 + 6, STACK), f"{STACK:.0f}")
    gap = STEP - (AD_W / 2 + PACK_W / 2)
    under = FLOOR + PACK_WIDE_Z - LOW - LOW_T
    s.annotate(f"pack to lid: {gap:.1f} beside, {under:.1f} under", ((STEP + AD_W / 2 + PACK_W / 2) / 2, 45), (100, 80), fontsize=9, color="#a00",
               ha="center", arrowprops=dict(arrowstyle="->", color="#a00"))
    s.set_title("Section across adapter and driver")
    s.set_xlim(-20, BX1 + 16); s.set_ylim(-8, 116)
    # section along the adapter, through the rocker
    yb = AY1 + SLOT
    box(e, BOT, 0, TOP - BOT, FLOOR, "#444", fa=.5)
    box(e, 0, FLOOR, AD_L, AD_H, "#e69f00", "ADAPTER")
    box(e, -PACK_BOT_OVER, FLOOR + PACK_WIDE_Z, AD_L + PACK_BOT_OVER + PACK_TOP_OVER, PACK_TOP_Z - PACK_WIDE_Z, "#999",
        "PACK (from photo, simplified)", "--", .1)
    box(e, AY1, FLOOR + ROCKER_Z[0], 3, ROCKER_Z[1] - ROCKER_Z[0], "k", fa=.8)
    e.plot([AY1, yb + WALL + 2], [FLOOR + WIRE_Z] * 2, color="#d62728", lw=5, alpha=.5)
    box(e, yb, FLOOR, WALL, BAY_H - LID - FLOOR, "#444", fa=.5)
    box(e, TOP - WALL, FLOOR, WALL, BAY_H - LID - FLOOR, "#444", fa=.5)
    box(e, yb, BAY_H - LID, TOP - yb, LID, "#444", fa=.5)
    e.text((yb + TOP) / 2, 12, "wire\nbay", ha="center", va="center", fontsize=8)
    e.annotate("finger", (AY1 + 5, FLOOR + 12), (yb + 18, 62), color="#a00", ha="center",
               arrowprops=dict(arrowstyle="-|>", color="#a00", lw=3))
    dim(e, (AY1, -5), (yb, -5), f"{SLOT:.0f}")
    e.set_title("Section along the adapter, through the rocker")
    e.set_xlim(-60, TOP + 10); e.set_ylim(-12, 116)

    for ax in (a, s, e):
        ax.set_aspect("equal"); ax.grid(alpha=.2); ax.set_xlabel("mm")
    fig.suptitle("Light power box, layout v0.6 (battery position from photos)", fontsize=14)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "light_power_box_sketch.png")
    fig.savefig(out, dpi=100)
    assert FLOOR + FU_H < STACK - LID and FUY > BKY + BK_D
    print(out, f"buck to fuse {FUY - BKY - BK_D:.1f}, fuse top to lid {STACK - LID - FLOOR - FU_H:.1f},", f"footprint {BX1 + WALL:.1f} x {TOP - BOT:.1f}, height {STACK:.1f}, pack gap {gap:.1f}, under {under:.1f}, cutoff to step wall {cc - CO_W/2 - STEP - WALL:.1f}")
