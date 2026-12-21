"""Light optic v1: one clear-resin print over the AXP90 light head, 2026-12-19 (geometry: LIGHT_COOLING_HANDOFF.md,
sketch: designs/sketches/lamp_optic_v1_sketch.py).

Lamp frame: z = mm above the LED's emitting surface (backplate top 5.2, backplate tab top 6.7 at the screws), r from
the lamp axis. Printed UPSIDE DOWN: the flat cap top (lamp z = Z_TOP) is on the build plate, print y = Z_TOP - z.
  - cone: 45 deg off the axis, mylar on its underside (applied after printing), Ø18 hole at z 12, even 2.75 mm wall;
    joins the inside of the shell's chamfer at r ~37, z ~40. Chamber-side face is a 45 deg overhang in print (no
    supports possible inside: user accepted, test strip). Cable slot along -x, open to the Ø18 hole, out to r 21.
    Three Ø3 vents near its top, under the mylar, so the chamber is not a suction cup while printing.
  - shell: flat cap (Ø70 flat, 2 mm), 7 mm 45 deg chamfer, sleeve Ø84 / Ø80 down to z 12, even 2 mm wall, no solid
    corner (a thick clear corner glows as a ring). Ring ridges (lenticular diffuser): outside of the sleeve and the
    cap's underside, 0.4 mm pitch, 0.15 mm tall, rounded; vertical flutes of the same profile inside the sleeve
    (sideways spread; the rings alone made a bright vertical stripe), rings on the pillar and buttress faces too.
    None on the chamfer (it faces down in print).
  - cap underside: Ø27 boss (under the helix's Ø27.5 base) (5 mm with the cap) for the helix's SMA bulkhead; counterbore Ø12 from the flat top to a
    1.7 mm floor (5 mm spare thread - 3.3 mm nut + flat + spring washer, user), hole for the 1/4"-36 thread; six
    tapered ribs out to the chamfer, clear of the cable's azimuth (-x).
  - four pillars (outside the sleeve, at the 45 deg azimuths) each carry a 45 deg buttress down to a foot pad on a
    backplate tab, under the same M2.5 nut as the CPU plate (80 mm square, user), so lamp + helix stay one unit with
    the cooler. 2026-12-20 (user): no resin round the nut any more (the 7.1 mm hex nuts hit the old recess wall):
    the buttress is cleared to r 5.5 above each pad, so the pad cantilevers off the web, and three needle supports
    per pad (printed with the part, snap off) carry the pad's top face from the build plate.
Holes are drawn +RESIN_HOLE_COMP (print ~0.35 under). Everything else is self-supporting in this orientation.

Viewer: python generate.py light_optic_v1.  Print: python to_goo.py light_optic_v1 --gpu.  Clear blue + Tenacious.
"""
import numpy as np
from geometry import implicit_piece

SUPPORTS = False
EXPOSURE_S = 2.5                 # Siraya Ultra-Clear: calibration 2026-12-20, A (2.5 s) best, B (2.25) equal
BOTTOM_EXPOSURE_S = 15.0         # Ultra-Clear: the 60 % card (~9 s bottom) held, 50 % (7.5 s) didn't -> x1.7
RESIN_HOLE_COMP = 0.35

# ── optic (mm, lamp frame) ──
R_HOLE, Z_TIP, R_RIM = 9.0, 12.0, 40.0
T_CONE, T_SLV, T_CAP = 2.75, 2.0, 2.0
Z_RIM = Z_TIP + (R_RIM - R_HOLE)                         # 43: cap underside
Z_TOP = Z_RIM + T_CAP                                    # 45: flat top, on the plate
R_OUT = R_RIM + T_SLV                                    # 42
CHAMF = 7.0
K_IN = T_SLV * np.tan(np.radians(22.5))                  # inner chamfer offset for an even wall
Z_CH_O, Z_CH_I = Z_TOP - CHAMF, Z_TOP - CHAMF - K_IN     # 38, 37.17: where the chamfers meet the sleeve
DZ_CONE = T_CONE * np.sqrt(2)                            # vertical thickness of the 45 deg wall
R_FLAT_I = R_RIM - (Z_RIM - Z_CH_I)                      # 34.2: where the cap's underside meets the inner chamfer
RIDGE_P, RIDGE_H = 0.4, 0.15
N_FLUTE = int(round(2 * np.pi * 40.0 / 0.4))             # vertical flutes inside the sleeve, a whole number round
R_FLUTE = N_FLUTE * 0.4 / (2 * np.pi)                    # radius that makes the arc pitch exactly 0.4 (no seam)
EF_H, EF_IN = 0.8, 0.5          # elephant's foot (user, 2026-12-20: the first print flared at the flat top's edge):
                                 # the outline steps in by up to 0.5 mm over the first 0.8 mm off the plate; this also
                                 # leaves a lip for the scraper
NEEDLES = True                   # False: no print supports (the render mesh)
RIDGES = True                    # False: smooth shell (the render mesh; Blender adds the rings as a bump map)
# ── cable slot, vents ──
SLOT_W, SLOT_R = 3.0 + RESIN_HOLE_COMP, 21.0
VENT_R, VENT_D, VENT_AZ = 32.0, 3.0 + RESIN_HOLE_COMP, (0.0, 120.0, 240.0)   # clear of the slot (-x) and the ribs
# ── boss, SMA bulkhead (user: thread 11 + 2 mm hex; nut stack 3.3 compressed; 5 mm spare with the helix seated) ──
BOSS_R, BOSS_DEPTH = 13.5, 3.0                           # Ø27, hidden under the helix's Ø27.5 base (render: a
                                                         # clear Ø35 boss showed the LED around it); 5 mm total
FLOOR = 5.0 - 3.3                                        # 1.7 clamped floor
CB_D, SMA_D = 12.0 + RESIN_HOLE_COMP, 6.35 + 0.5          # counterbore for nut + washers; 1/4"-36 clearance
N_RIB, RIB_W, RIB_H0, RIB_H1, RIB_AZ0 = 6, 2.5, BOSS_DEPTH, 0.8, 30.0
# ── mount: pillars, buttresses, pads on the 80 mm square M2.5 screws ──
SCREW = 39.0                                             # screws at (+-39, +-39): 80 mm is outer-to-outer, ~78 c-c (user, 2026-12-20)
U_SCREW = SCREW * np.sqrt(2)                             # 56.6 along the diagonal
Z_TAB, PAD_T, PAD_R = 6.7, 3.0, 5.0                      # pad sits on the tab top, Ø10 x 3 (slimmed, user)
PIL_U0, PIL_U1, PIL_HW = R_OUT - 1.0, R_OUT + 3.0, 3.0   # pillar: 3 mm proud of the sleeve, 6 wide
BUT_HW = 3.0                                             # buttress web half-width: 6 mm, widening into the pad
M25_D = 2.9 + RESIN_HOLE_COMP
NUT_CLR_R = 5.5                                          # nothing above the pad inside this: 7.1 AF nut (8.2 corners)
                                                         # + a nut driver / socket (user, 2026-12-20)
# needle supports under each pad's top face (print: hanging from the build plate down to the pad)
NEEDLE_N, NEEDLE_DS, NEEDLE_R, NEEDLE_TIP_R = 3, 3.4, 0.9, 0.3   # 3 round the screw, Ø1.8, Ø0.6 contact
NEEDLE_TIP_L = 1.5                                       # cone length at the pad
NEEDLE_BASE_T, NEEDLE_BASE_R = 1.0, NEEDLE_DS + 1.6       # disc on the build plate
NEEDLE_RING_DZ, NEEDLE_RING_H, NEEDLE_RING_W = 8.0, 1.0, 0.8   # bracing rings through the 3 needles

HALF = U_SCREW / np.sqrt(2) + PAD_R + 0.5                # 46.5: plate footprint half-size
SIZE_Y = Z_TOP - Z_TAB                                   # 38.3 print height


def _ridge(s):
    """Rounded ridge height at coordinate s (mm), RIDGE_P pitch."""
    if not RIDGES:
        return s * 0.0
    q = (np.mod(s, RIDGE_P) - RIDGE_P / 2) / (RIDGE_P / 2)
    return RIDGE_H * np.sqrt(np.clip(1 - q * q, 0, 1))


def optic(x, y, z):
    X, Y = x - HALF, z - HALF                             # lamp x, lamp y (plate plane, centred)
    zl = Z_TOP - y                                       # lamp height of this layer (scalar)
    r = np.sqrt(X * X + Y * Y)
    solid = np.zeros_like(r, dtype=bool)

    # shell: flat cap + 45 deg chamfer + sleeve, even wall; ridges outside the sleeve and under the cap
    if Z_TIP <= zl <= Z_TOP:
        r_out = R_OUT - max(zl - Z_CH_O, 0.0) - EF_IN * max(zl - (Z_TOP - EF_H), 0.0) / EF_H
        r_in = R_RIM - max(zl - Z_CH_I, 0.0) if zl < Z_RIM else -1.0
        if zl <= Z_CH_I:                                     # vertical flutes on the sleeve's inside: sideways spread
            r_in = r_in - _ridge((np.arctan2(Y, X) + np.pi) * R_FLUTE)
        if zl <= Z_CH_O:
            r_out = r_out + _ridge(zl)                       # lenticular rings on the sleeve's outside
        solid |= (r <= r_out) & (r >= r_in)
    if Z_RIM - RIDGE_H <= zl < Z_RIM:                        # concentric rings under the cap
        solid |= (r > BOSS_R) & (r < R_FLAT_I) & (zl >= Z_RIM - _ridge(r))

    # cone: underside z = Z_TIP + (r - R_HOLE), 2.75 mm wall above it, clipped by the shell's inside
    zu = Z_TIP + (r - R_HOLE)
    cone = (zl >= zu) & (zl <= zu + DZ_CONE) & (r >= R_HOLE) & (zl <= Z_RIM) \
        & (r <= R_OUT - max(zl - Z_CH_O, 0.0))            # never past the chamfer's outside
    solid |= cone

    # boss and ribs under the cap
    if Z_RIM - BOSS_DEPTH <= zl < Z_RIM:
        solid |= r <= BOSS_R
        r_end = R_FLAT_I - 0.5                                # runs into the chamfer
        h_rib = RIB_H0 - (RIB_H0 - RIB_H1) * np.clip((r - BOSS_R) / (r_end - BOSS_R), 0, 1)
        for k in range(N_RIB):
            a = np.radians(RIB_AZ0 + 360.0 / N_RIB * k)
            t = -X * np.sin(a) + Y * np.cos(a); u = X * np.cos(a) + Y * np.sin(a)
            solid |= (np.abs(t) <= RIB_W / 2) & (u >= BOSS_R - 1) & (u <= r_end + 1.5) & (zl >= Z_RIM - h_rib)

    # pillars + buttresses + pads at the four diagonal azimuths
    for sx in (-1, 1):
        for sy in (-1, 1):
            u = (sx * X + sy * Y) / np.sqrt(2); t = (sx * X - sy * Y) / np.sqrt(2)
            rg = _ridge(zl)                                  # rings on the pillar and web faces too: no clear windows
            pil = (u >= PIL_U0) & (u <= PIL_U1 + rg) & (np.abs(t) <= PIL_HW + rg) & (zl >= Z_TIP) \
                & (zl <= Z_CH_O - 4.0 + (PIL_U1 - u))           # 45 deg top running into the chamfer
            u_out = U_SCREW + PAD_R
            z_bot = np.where(u >= U_SCREW - PAD_R, Z_TAB, Z_TAB + 1.0)   # only the pad touches the tab
            hw = BUT_HW + np.clip(u - (U_SCREW - PAD_R - (PAD_R - BUT_HW)), 0, PAD_R - BUT_HW)   # web -> pad, 45 deg
            but = (u >= PIL_U0) & (np.abs(t) <= hw + rg) & (zl >= z_bot) & (zl <= Z_TAB + PAD_T + (u_out - u)) \
                & ((u <= U_SCREW) | ((u - U_SCREW) ** 2 + t * t <= PAD_R ** 2))
            ds = np.sqrt((u - U_SCREW) ** 2 + t * t)
            clear = (zl > Z_TAB + PAD_T) & (ds < NUT_CLR_R)
            solid |= (pil | but) & ~clear
            solid &= ~(ds < M25_D / 2)
            # needles: from the build plate (cap top plane) down to the pad's top face
            z_pad = Z_TAB + PAD_T
            if NEEDLES and zl > z_pad:
                for k in range(NEEDLE_N):
                    a = np.radians(90.0 + 360.0 / NEEDLE_N * k)          # one points back toward the lamp
                    nu, nt = U_SCREW - NEEDLE_DS * np.cos(a), NEEDLE_DS * np.sin(a)
                    rr = NEEDLE_TIP_R + (NEEDLE_R - NEEDLE_TIP_R) * np.clip((zl - z_pad) / NEEDLE_TIP_L, 0, 1)
                    solid |= (u - nu) ** 2 + (t - nt) ** 2 <= rr ** 2
                if zl >= Z_TOP - NEEDLE_BASE_T:
                    solid |= ds <= NEEDLE_BASE_R
                zr = zl - (z_pad + NEEDLE_TIP_L + 2.0)
                if zr > 0 and np.mod(zr, NEEDLE_RING_DZ) < NEEDLE_RING_H:
                    solid |= np.abs(ds - NEEDLE_DS) <= NEEDLE_RING_W / 2

    # holes: Ø18 cone hole, counterbore + SMA hole, cable slot, vents
    solid &= ~((r < R_HOLE) & (zl < Z_RIM - BOSS_DEPTH))
    if zl > Z_RIM - BOSS_DEPTH + FLOOR:
        solid &= ~(r < CB_D / 2 + EF_IN * max(zl - (Z_TOP - EF_H), 0.0) / EF_H)   # same foot, the other way
    solid &= ~(r < SMA_D / 2)
    solid &= ~((X < 0) & (-X <= SLOT_R) & (np.abs(Y) <= SLOT_W / 2) & (zl < Z_RIM - BOSS_DEPTH))
    for a in VENT_AZ:
        cx, cy = VENT_R * np.cos(np.radians(a)), VENT_R * np.sin(np.radians(a))
        solid &= ~(((X - cx) ** 2 + (Y - cy) ** 2 < (VENT_D / 2) ** 2) & (zl < Z_RIM - 0.5))
    return solid


PIECES = [implicit_piece(2 * HALF, SIZE_Y, 2 * HALF, optic, x0=-HALF, z0=-HALF)]
