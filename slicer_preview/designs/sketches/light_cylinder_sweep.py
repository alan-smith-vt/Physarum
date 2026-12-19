"""Cylinder lamp (HALO-style) over the as-built light head, sized to a target pattern, 2026-12-19 (quick estimate).

Target (user, 2026-12-19): even intensity from the lamp axis out to LIT = 125 deg off it, nothing past CUT = 140 deg
(the operator's eyes sit 149-161 deg off the axis at every carry angle: light_test_cases_sketch.py). One pattern
covers every carry angle because the stick only turns it.

Optic family, axisymmetric, mm above the emitter surface (window top = 5.2, see light_cone_head_sweep.py):
  riser      mirror-lined tube, radius R, from the backplate (5.2) up to z_b; R = the opal tube's radius
  opal tube  diffusing cylinder, radius R, from z_b to z_top = z_b + H
  cap        opal disc at z_top; optionally with a mirror cone hanging under its centre (apex down, half-angle
             alpha_c, base radius r_c) that throws the axial light onto the tube
  skirt      optional opaque ring at the tube's bottom edge (z_b), skirt mm wide, to cut the light past CUT
Source: rays leaving the backplate window (light_cone_head_sweep.emit: 30 mm Lambertian disc, glass, 25 x 30 window).
Opal: each hit transmits TAU (Lambertian outward) or scatters back RHO (Lambertian inward), rest absorbed (sampled
by Russian roulette). Mirrors REFL. Rays going back down to the backplate are lost; light leaving the tube downward
that is still over the cooler (95 x 94.5) when it reaches the backplate height is lost.
Score: CV of the intensity over 0..LIT deg (equal solid-angle bins) + 3 x the output fraction past CUT deg.

    python light_cylinder_sweep.py -> light_head_renders/cylinder_sweep.png
"""
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import light_cone_head_sweep as H                       # noqa: E402  (emit, BOX, window geometry, xp)

xp = H.xp
OUT = H.OUT
Z0 = H.Z_WIN1                                           # backplate top, 5.2 mm above the emitter
TAU, RHO, REFL = 0.65, 0.30, 0.90                       # [GUESS] opal acrylic / mirror film
LIT, CUT = 125.0, 140.0
NB = 72; EDGES = np.linspace(1, -1, NB + 1)             # equal solid-angle bins in cos(theta off the axis)
TH = np.degrees(np.arccos(0.5 * (EDGES[1:] + EDGES[:-1])))
MAX_BOUNCE = 8


def lambert(n_vec, g, m):
    """Lambertian directions about unit normals n_vec (m x 3)."""
    u = g.random(m); ph = 2 * np.pi * g.random(m); s = xp.sqrt(u)
    a = xp.where(xp.abs(n_vec[:, 2:3]) < 0.9, xp.asarray([[0.0, 0, 1]]), xp.asarray([[1.0, 0, 0]]))
    t1 = xp.cross(n_vec, a); t1 /= xp.linalg.norm(t1, axis=1, keepdims=True); t2 = xp.cross(n_vec, t1)
    return (s * xp.cos(ph))[:, None] * t1 + (s * xp.sin(ph))[:, None] * t2 + xp.sqrt(1 - u)[:, None] * n_vec


def trace(O, D, g, R, z_b, Hh, r_c=0.0, alpha_c=45.0, skirt=0.0):
    """Returns escaping directions and weights."""
    z_top = z_b + Hh; tc = np.tan(np.radians(alpha_c)); z_a = z_top - (r_c / tc if r_c > 0 else 0)
    O, D = O.copy(), D.copy(); w = xp.ones(len(O)); alive = xp.ones(len(O), bool)
    out_d, out_w = [], []
    for _ in range(MAX_BOUNCE):
        if not bool(alive.any()):
            break
        O, D, w = O[alive], D[alive], w[alive]
        n = len(O); ox, oy, oz, dx, dy, dz = O[:, 0], O[:, 1], O[:, 2], D[:, 0], D[:, 1], D[:, 2]
        inf = xp.full(n, xp.inf)
        # tube wall (riser or opal), from inside
        a = dx * dx + dy * dy; b = 2 * (ox * dx + oy * dy); c = ox * ox + oy * oy - R * R
        t_w = (-b + xp.sqrt(xp.maximum(b * b - 4 * a * c, 0))) / xp.maximum(2 * a, 1e-12)
        zw = oz + t_w * dz
        t_w = xp.where((a > 1e-12) & (t_w > 1e-6) & (zw >= Z0) & (zw <= z_top), t_w, inf)
        # cap plane (outside the cone base) and floor
        t_cap = xp.where(dz > 1e-9, (z_top - oz) / xp.where(dz > 1e-9, dz, 1), inf)
        t_cap = xp.where(t_cap > 1e-6, t_cap, inf)
        t_fl = xp.where(dz < -1e-9, (Z0 - oz) / xp.where(dz < -1e-9, dz, -1), inf)
        t_fl = xp.where(t_fl > 1e-6, t_fl, inf)
        # hanging mirror cone: r = tc (z - z_a), z in [z_a, z_top]
        t_cn = inf
        if r_c > 0:
            ca = a - (tc * dz) ** 2; cb = 2 * (ox * dx + oy * dy - tc * tc * (oz - z_a) * dz)
            cc = ox * ox + oy * oy - (tc * (oz - z_a)) ** 2; disc = cb * cb - 4 * ca * cc
            sq = xp.sqrt(xp.maximum(disc, 0))
            for s in (-1, 1):
                ti = (-cb + s * sq) / xp.where(xp.abs(ca) > 1e-12, 2 * ca, 1e-12); zi = oz + ti * dz
                ok = (disc >= 0) & (ti > 1e-6) & (zi >= z_a) & (zi <= z_top)
                t_cn = xp.where(ok & (ti < t_cn), ti, t_cn)
        t = xp.minimum(xp.minimum(t_w, t_cap), xp.minimum(t_fl, t_cn))
        P = O + xp.where(xp.isfinite(t), t, 0)[:, None] * D
        hit_w, hit_cap = (t == t_w) & xp.isfinite(t), (t == t_cap) & xp.isfinite(t) & (t != t_w)
        hit_cn = (t == t_cn) & xp.isfinite(t)
        alive = xp.zeros(n, bool)
        newD = D.copy()
        rad = xp.maximum(xp.hypot(P[:, 0], P[:, 1]), 1e-9)
        rho_hat = xp.stack([P[:, 0] / rad, P[:, 1] / rad, xp.zeros(n)], 1)
        # mirror riser
        mr = hit_w & (P[:, 2] < z_b)
        refl = D - 2 * (D * rho_hat).sum(1)[:, None] * rho_hat
        newD = xp.where(mr[:, None], refl, newD); w = xp.where(mr, w * REFL, w); alive |= mr
        # hanging cone
        if r_c > 0:
            nc = xp.concatenate([rho_hat[:, :2], xp.full((n, 1), -tc)], 1) / np.sqrt(1 + tc * tc)
            refl = D - 2 * (D * nc).sum(1)[:, None] * nc
            newD = xp.where(hit_cn[:, None], refl, newD); w = xp.where(hit_cn, w * REFL, w); alive |= hit_cn
        # opal: tube band or cap
        op = (hit_w & ~mr) | hit_cap
        nrm = xp.where(hit_cap[:, None], xp.asarray([[0.0, 0, 1]]), rho_hat)
        u = g.random(n); through = u < TAU / (TAU + RHO)
        dirs = lambert(xp.where(through[:, None], nrm, -nrm), g, n)
        w = xp.where(op, w * (TAU + RHO), w)
        esc = op & through
        back = op & ~through
        newD = xp.where(op[:, None], dirs, newD); alive |= back
        # escaping light: lost on the cooler if heading down while still over it at the backplate height
        tb = (Z0 - P[:, 2]) / xp.where(dirs[:, 2] < 0, dirs[:, 2], -1.0)
        over = (dirs[:, 2] < 0) & (xp.abs(P[:, 0] + tb * dirs[:, 0]) < H.BOX[0]) \
            & (xp.abs(P[:, 1] + tb * dirs[:, 1]) < H.BOX[1])
        ts = (z_b - P[:, 2]) / xp.where(dirs[:, 2] < 0, dirs[:, 2], -1.0)          # opaque skirt ring at z_b
        on_skirt = (dirs[:, 2] < 0) & (skirt > 0) & (xp.hypot(P[:, 0] + ts * dirs[:, 0], P[:, 1] + ts * dirs[:, 1])
                                                      < R + skirt)
        keep = esc & ~over & ~on_skirt
        out_d.append(dirs[keep]); out_w.append(w[keep])
        O = P + newD * 1e-4; D = newD
    return xp.concatenate(out_d), xp.concatenate(out_w)


def pattern(d, w, n_emitted):
    """Intensity per equal-solid-angle bin, 1 = all LED flux spread over the sphere."""
    h, _ = xp.histogram(-d[:, 2], xp.asarray(EDGES[::-1]), weights=w)          # bins by cos(theta), ascending
    return H.to_np(h) / (n_emitted / NB)                       # bin 0 = along the axis, like TH


def score(I):
    lit, cut = TH <= LIT, TH > CUT
    cv = float(np.std(I[lit]) / np.mean(I[lit])); f_cut = float(I[cut].sum() / max(I.sum(), 1e-12))
    return cv + 3 * f_cut, cv, f_cut


if __name__ == '__main__':
    t0 = time.time()
    N = 150_000
    O, D, G, f_win = H.emit(N)
    grid = [(R, zb, Hh, round(fr * R, 1), 45.0, sk)
            for R, zb, Hh, fr, sk in product([20, 23, 26, 32, 40], [Z0, 15, 20, 25, 30], [20, 30, 40, 50],
                                             [0, 0.4, 0.7], [0, 10])]
    res = []
    for p in grid:
        d, w = trace(O, D, G, *p)
        I = pattern(d, w, N); s, cv, fc = score(I)
        res.append((s, cv, fc, float(w.sum()) / N, p))
    res.sort(key=lambda r: r[0])
    print(f'{len(grid)} designs x {len(O):,} window rays: {time.time() - t0:.0f} s')
    print(' score   CV  past140  out | R   z_b   H   cone r_c  skirt  (top = z_b + H, mm above the emitter)')
    for r in res[:12]:
        R, zb, Hh, rc, al, sk = r[4]
        print(f' {r[0]:.3f} {r[1]:.2f}  {r[2]:5.1%}  {r[3]:.0%} | {R:2d} {zb:5.1f} {Hh:3d}  {rc:5.1f}  {sk:3d}   top {zb + Hh:.0f}')
    for lab, sel in (('no hanging cone', lambda p: p[3] == 0), ('no riser', lambda p: p[1] == Z0),
                     ('no skirt', lambda p: p[5] == 0), ('top <= 50 mm', lambda p: p[1] + p[2] <= 50),
                     ('R <= 32', lambda p: p[0] <= 32), ('R <= 32, top <= 60', lambda p: p[0] <= 32 and p[1] + p[2] <= 60)):
        b = min((r for r in res if sel(r[4])), key=lambda r: r[0])
        print(f' best {lab:16s}: score {b[0]:.3f} CV {b[1]:.2f} past140 {b[2]:.1%} out {b[3]:.0%} | {b[4]}')

    # figure: the top 3 distinct + best compact, traced with more rays
    picks = []
    for sel in ((lambda p: True), (lambda p: p[0] == 26), (lambda p: p[0] == 40), (lambda p: p[1] == Z0)):
        b = min((r for r in res if sel(r[4])), key=lambda r: r[0])
        if b not in picks:
            picks.append(b)
    O2, D2, G2, _ = H.emit(1_500_000, seed=3)
    fig = plt.figure(figsize=(22, 10))
    ax = fig.add_axes([0.03, 0.08, 0.4, 0.84]); ax.set_aspect('equal')
    ax.add_patch(Rectangle((-H.BOX[0], -40), 2 * H.BOX[0], 40 + Z0, fc='#444', ec='k'))
    ax.text(0, -20, 'AXP90 cooler + fan', ha='center', color='w')
    ax.add_patch(Rectangle((-15, -0.5), 30, 0.5, fc='#f1c40f'))
    ax2 = fig.add_axes([0.48, 0.1, 0.5, 0.8])
    target = np.clip((CUT - TH) / (CUT - LIT), 0, 1)
    cols = plt.cm.plasma(np.linspace(0, 0.8, len(picks)))
    for k, (col, r) in enumerate(zip(cols, picks)):
        R, zb, Hh, rc, al, sk = r[4]; zt = zb + Hh; off = (k - 1.5) * 1.2
        ax.plot([R + off, R + off], [Z0, zb], color=col, lw=2, ls=':')                     # riser
        ax.plot([R + off, R + off], [zb, zt], color=col, lw=4)                             # opal tube
        ax.plot([-R - off, -R - off], [zb, zt], color=col, lw=4); ax.plot([-R - off, -R - off], [Z0, zb], color=col,
                                                                          lw=2, ls=':')
        ax.plot([-R, R], [zt + off, zt + off], color=col, lw=2)
        if sk:
            ax.plot([R + off, R + off + sk], [zb, zb], color=col, lw=3); ax.plot([-R - off, -R - off - sk], [zb, zb],
                                                                                 color=col, lw=3)
        if rc > 0:
            za = zt - rc / np.tan(np.radians(al))
            ax.plot([-rc, 0, rc], [zt, za, zt], color=col, lw=2)
        d, w = trace(O2, D2, G2, *r[4]); I = pattern(d, w, 1_500_000)
        ax2.plot(TH, I / I[TH <= LIT].mean(), color=col, lw=2,
                 label=f'R {R}, riser to {zb:.0f}, tube {Hh}' + (f', cone r {rc} @{al:.0f}°' if rc else '')
                 + (f', skirt {sk}' if sk else '')
                 + f'  (CV {r[1]:.2f}, {r[2]:.0%} past 140°, {r[3]:.0%} out)')
    ax2.plot(TH, target, 'k--', lw=2, label='target')
    ax2.axvline(90, color='#999', lw=0.8); ax2.text(91, 0.05, 'LED plane', fontsize=9)
    ax2.set_xlabel('angle off the lamp axis (deg)'); ax2.set_ylabel('intensity / mean over 0-125°')
    ax2.set_xlim(0, 180); ax2.grid(alpha=0.3); ax2.legend(fontsize=9, loc='lower left')
    ax.set_xlim(-60, 60); ax.set_ylim(-40, max(r[4][1] + r[4][2] for r in picks) + 10); ax.grid(alpha=0.3)
    ax.set_title('Section, mm above the emitter: dotted = mirror riser, thick = opal tube, top = opal cap '
                 '(+ hanging mirror cone)', fontsize=10)
    fig.suptitle(f'Cylinder lamp sweep over the as-built head: target even to {LIT:.0f}° off the axis, dark past '
                 f'{CUT:.0f}° (quick estimate; opal T {TAU}, back-scatter {RHO}, mirror {REFL})', fontsize=13)
    out = OUT / 'cylinder_sweep.png'; fig.savefig(out, dpi=70); print(out)
