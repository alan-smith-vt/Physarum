"""The user's optic (2026-12-19) over the as-built head, swept against the no-glare target (quick estimate).

Design (user): a wide mirror cone (mylar on both sides), rim Ø80, tip down with a hole at the bottom; a diffuser
cap on the rim; a small Ø27 mirror cone above the LED whose shadow holds the helical GNSS antenna.
Modelled as (mm above the emitter surface; window source and cooler blocker from light_cone_head_sweep.py):
  big cone     r = r_hole at z_tip, opening at alpha_b off the axis to the rim R_RIM at z_rim; specular both sides.
               The hole size sets how much light goes up inside to the cap (the forward light).
  shadow cone  base Ø27 at the cap plane (the antenna sits on that base, above every piece of mylar, since aluminised
               mylar blocks GNSS), apex down, half-angle alpha_s; specular.
  cap          diffuser annulus at z_rim from the shadow cone's base out to the rim (TAU through, RHO back).
  antenna      blocker: cylinder Ø ANT_D, ANT_H tall, on the shadow cone's base [GUESS].
  variant B    + a diffusing sleeve (printed white / diffuser film) at the rim radius from z_tip up to the rim,
               in place of an open side: catches the light the cone's underside throws outward.
Target and score as light_cylinder_sweep.py: even out to 125 deg off the axis, dark past 140 deg.

    python light_user_cone_sweep.py -> light_head_renders/user_cone_sweep.png
"""
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import light_cone_head_sweep as H                       # noqa: E402
import light_cylinder_sweep as C                        # noqa: E402

xp = H.xp
Z0 = H.Z_WIN1
R_RIM = 40.0; R_SH = 13.5                               # [USER] Ø80 cone, Ø27 shadow cone
ANT_D, ANT_H = 25.0, 60.0                               # [USER] helix Ø25 x 60
ANT_BASE = 27.5                                         # [USER] its base
TAU, RHO, REFL = C.TAU, C.RHO, C.REFL
INF = float('inf')


def cone_t(O, D, c0, c1, za, zb):
    """Nearest t > 0 on r = c0 + c1 z, z in [za, zb] (r >= 0)."""
    ox, oy, oz, dx, dy, dz = O[:, 0], O[:, 1], O[:, 2], D[:, 0], D[:, 1], D[:, 2]
    k = c0 + c1 * oz
    a = dx * dx + dy * dy - (c1 * dz) ** 2; b = 2 * (ox * dx + oy * dy - k * c1 * dz); c = ox * ox + oy * oy - k * k
    disc = b * b - 4 * a * c; sq = xp.sqrt(xp.maximum(disc, 0)); t = xp.full(len(O), INF)
    aa = xp.where(xp.abs(a) > 1e-12, a, 1e-12)
    for s in (-1, 1):
        ti = (-b + s * sq) / (2 * aa); zi = oz + ti * dz
        ok = (disc >= 0) & (ti > 1e-6) & (zi >= za) & (zi <= zb) & (c0 + c1 * zi >= 0)
        t = xp.where(ok & (ti < t), ti, t)
    return t


def cyl_t(O, D, R, za, zb):
    ox, oy, oz, dx, dy, dz = O[:, 0], O[:, 1], O[:, 2], D[:, 0], D[:, 1], D[:, 2]
    a = dx * dx + dy * dy; b = 2 * (ox * dx + oy * dy); c = ox * ox + oy * oy - R * R
    disc = b * b - 4 * a * c; sq = xp.sqrt(xp.maximum(disc, 0)); t = xp.full(len(O), INF)
    aa = xp.maximum(a, 1e-12)
    for s in (-1, 1):
        ti = (-b + s * sq) / (2 * aa); zi = oz + ti * dz
        ok = (disc >= 0) & (a > 1e-12) & (ti > 1e-6) & (zi >= za) & (zi <= zb)
        t = xp.where(ok & (ti < t), ti, t)
    return t


def plane_t(O, D, h, r0, r1):
    dz = D[:, 2]; t = (h - O[:, 2]) / xp.where(xp.abs(dz) > 1e-12, dz, 1e-12)
    p = O + t[:, None] * D; r = xp.hypot(p[:, 0], p[:, 1])
    return xp.where((t > 1e-6) & (r >= r0) & (r <= r1) & (xp.abs(dz) > 1e-12), t, INF)


def geometry(r_hole, alpha_b, z_tip, alpha_s):
    tb, ts = np.tan(np.radians(alpha_b)), np.tan(np.radians(alpha_s))
    z_rim = z_tip + (R_RIM - r_hole) / tb
    z_as = z_rim - R_SH / ts
    return tb, ts, z_rim, z_as


def valid(r_hole, alpha_b, z_tip, alpha_s):
    tb, ts, z_rim, z_as = geometry(r_hole, alpha_b, z_tip, alpha_s)
    if z_as < Z0 + 1:
        return False
    if z_as < z_tip and (z_tip - z_as) * ts >= r_hole:       # the shadow cone would not fit through the hole
        return False
    return True


def trace(O, D, g, r_hole, alpha_b, z_tip, alpha_s, sleeve=False, inner_mirror=True, shadow=True,
          cone_diffuser=None, wall=None):
    """inner_mirror=False: the big cone's top side and the shadow cone absorb (worst case, no mylar inside).
    cone_diffuser=(tau, rho): the big cone is a frosted wall (no mylar) that transmits tau / scatters back rho,
    Lambertian, instead of a mirror (2026-12-21: the clear print with no mylar looked better).
    wall=(tau, rho): use these for the cap and sleeve instead of the opal TAU / RHO."""
    tb, ts, z_rim, z_as = geometry(r_hole, alpha_b, z_tip, alpha_s)
    c0b = r_hole - z_tip * tb
    w = xp.ones(len(O)); out_d, out_w = [], []
    O, D = O.copy(), D.copy()
    for _ in range(C.MAX_BOUNCE):
        if len(O) == 0:
            break
        n = len(O)
        ant = xp.minimum(cyl_t(O, D, ANT_D / 2, z_rim, z_rim + ANT_H), plane_t(O, D, z_rim + ANT_H, 0, ANT_D / 2))
        if not shadow:                                  # no shadow cone: the antenna's boss (Ø ANT_BASE) absorbs
            ant = xp.minimum(ant, plane_t(O, D, z_rim, 0, ANT_BASE / 2))
        ts_ = dict(big=cone_t(O, D, c0b, tb, z_tip, z_rim),
                   sh=cone_t(O, D, -z_as * ts, ts, z_as, z_rim) if shadow else xp.full(n, INF),
                   cap=plane_t(O, D, z_rim, R_SH if shadow else ANT_BASE / 2, R_RIM),
                   ant=ant,
                   sl=cyl_t(O, D, R_RIM, z_tip, z_rim) if sleeve else xp.full(n, INF))
        t = xp.minimum(xp.minimum(xp.minimum(ts_['big'], ts_['sh']), xp.minimum(ts_['cap'], ts_['ant'])), ts_['sl'])
        hit = xp.isfinite(t)
        P = O + xp.where(hit, t, 0)[:, None] * D
        # escaping: no hit; lost on the cooler if heading down over it
        esc = ~hit
        tb_ = (Z0 - O[:, 2]) / xp.where(D[:, 2] < 0, D[:, 2], -1.0)
        over = (D[:, 2] < 0) & (xp.abs(O[:, 0] + tb_ * D[:, 0]) < H.BOX[0]) & (xp.abs(O[:, 1] + tb_ * D[:, 1]) < H.BOX[1])
        out_d.append(D[esc & ~over]); out_w.append(w[esc & ~over])
        rad = xp.maximum(xp.hypot(P[:, 0], P[:, 1]), 1e-9)
        rho = xp.stack([P[:, 0] / rad, P[:, 1] / rad, xp.zeros(n)], 1)
        newD = D.copy(); alive = xp.zeros(n, bool)
        for key, c1 in (('big', tb), ('sh', ts)):                 # mirrors
            m = hit & (t == ts_[key])
            if key == 'big' and cone_diffuser is not None:
                nc = xp.concatenate([rho[:, :2], xp.full((n, 1), -c1)], 1) / np.sqrt(1 + c1 * c1)
                ct, cr = cone_diffuser
                fwd = xp.where(((D * nc).sum(1) > 0)[:, None], nc, -nc)
                thr = g.random(n) < ct / (ct + cr)
                dirs = C.lambert(xp.where(thr[:, None], fwd, -fwd), g, n)
                newD = xp.where(m[:, None], dirs, newD); w = xp.where(m, w * (ct + cr), w); alive |= m
                continue
            nc = xp.concatenate([rho[:, :2], xp.full((n, 1), -c1)], 1) / np.sqrt(1 + c1 * c1)
            if not inner_mirror:                                   # top side of the big cone, or the shadow cone
                m = m & ((D * nc).sum(1) < 0) if key == 'big' else m & False
            newD = xp.where(m[:, None], D - 2 * (D * nc).sum(1)[:, None] * nc, newD)
            w = xp.where(m, w * REFL, w); alive |= m
        for key in ('cap', 'sl'):                                  # diffusers
            m = hit & (t == ts_[key]) & ~(t == ts_['big']) & ~(t == ts_['sh'])
            nrm = xp.asarray([[0.0, 0, 1]]) if key == 'cap' else rho
            nrm = xp.broadcast_to(nrm, (n, 3))
            fwd = xp.where(((D * nrm).sum(1) > 0)[:, None], nrm, -nrm)
            wt, wr = wall if wall is not None else (TAU, RHO)
            thr = g.random(n) < wt / (wt + wr)
            dirs = C.lambert(xp.where(thr[:, None], fwd, -fwd), g, n)
            newD = xp.where(m[:, None], dirs, newD); w = xp.where(m, w * (wt + wr), w); alive |= m
        # antenna absorbs
        O, D, w = (P + newD * 1e-4)[alive], newD[alive], w[alive]
    return xp.concatenate(out_d), xp.concatenate(out_w)


if __name__ == '__main__':
    t0 = time.time(); N = 150_000
    O, D, G, _ = H.emit(N)
    holes = [6, 9, 12, 15, 18, 21, 25]
    grid = [(rh, ab, zt, as_, sl) for rh, ab, zt, as_, sl in product(holes, [50, 60, 68, 75, 82], [8, 12, 18, 25, 35],
                                                                     [30, 45, 60], [False, True])
            if valid(rh, ab, zt, as_)]
    res = []
    for p in grid:
        d, w = trace(O, D, G, *p)
        I = C.pattern(d, w, N); s, cv, fc = C.score(I)
        res.append((s, cv, fc, float(w.sum()) / N, p, I))
    res.sort(key=lambda r: r[0])
    print(f'{len(grid)} designs: {time.time() - t0:.0f} s')
    print('score   CV  past140 out | hole Ø  cone°  tip  shadow°  sleeve  rim z')
    for r in res[:10]:
        rh, ab, zt, as_, sl = r[4]
        print(f'{r[0]:.3f} {r[1]:.2f} {r[2]:6.1%} {r[3]:.0%} | {2 * rh:5.0f}  {ab:4d}  {zt:4d}  {as_:5d}   {"yes" if sl else "no ":3s}'
              f'   {geometry(rh, ab, zt, as_)[2]:5.1f}')
    for sl in (False, True):
        print(f'by hole size, {"with" if sl else "no"} sleeve (best of the other parameters):')
        for rh in holes:
            cc = [r for r in res if r[4][0] == rh and r[4][4] == sl]
            if cc:
                b = min(cc, key=lambda r: r[0]); _, ab, zt, as_, _ = b[4]
                I = b[5]; fwd = I[C.TH <= 30].mean() / I[C.TH <= C.LIT].mean()
                print(f'  hole Ø{2 * rh:2d}: score {b[0]:.3f} CV {b[1]:.2f} past140 {b[2]:.1%} out {b[3]:.0%}  '
                      f'forward(0-30°)/mean {fwd:.2f}  | cone {ab}°, tip {zt}, shadow {as_}°')

    # figure: intensity curves for the best design at several hole sizes (no sleeve / sleeve) + the tube
    O2, D2, G2, _ = H.emit(1_000_000, seed=3)
    fig, axs = plt.subplots(1, 3, figsize=(24, 8.5), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    for ax, sl in zip(axs[:2], (False, True)):
        cols = plt.cm.viridis(np.linspace(0, 0.9, len(holes)))
        for col, rh in zip(cols, holes):
            cc = [r for r in res if r[4][0] == rh and r[4][4] == sl]
            if not cc:
                continue
            b = min(cc, key=lambda r: r[0]); d, w = trace(O2, D2, G2, *b[4]); I = C.pattern(d, w, 1_000_000)
            ax.plot(C.TH, I / I[C.TH <= C.LIT].mean(), color=col, lw=2,
                    label=f'hole Ø{2 * rh}: cone {b[4][1]}°, tip {b[4][2]}, shadow {b[4][3]}° (CV {b[1]:.2f}, {b[3]:.0%} out)')
        d, w = C.trace(O2, D2, G2, 26, 25, 40, 18.2, 45.0, 0); I = C.pattern(d, w, 1_000_000)
        ax.plot(C.TH, I / I[C.TH <= C.LIT].mean(), 'r:', lw=2, label='opal tube Ø52 (reference)')
        ax.plot(C.TH, np.clip((C.CUT - C.TH) / (C.CUT - C.LIT), 0, 1), 'k--', lw=2, label='target')
        ax.set_xlim(0, 180); ax.set_ylim(0, 2.2); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper right')
        ax.set_xlabel('angle off the lamp axis (deg)'); ax.set_ylabel('intensity / mean over 0-125°')
        ax.set_title(('with a diffusing sleeve at the rim' if sl else 'as planned: mirror cone, both sides')
                     + ' - best per hole size', fontsize=11)
    ax = axs[2]; ax.set_aspect('equal')
    b = res[0]; rh, ab, zt, as_, sl = b[4]; tb, ts, z_rim, z_as = geometry(rh, ab, zt, as_)
    ax.add_patch(Rectangle((-H.BOX[0], -30), 2 * H.BOX[0], 30 + Z0, fc='#444'))
    ax.add_patch(Rectangle((-15, -0.5), 30, 0.5, fc='#f1c40f'))
    for s in (-1, 1):
        ax.plot([s * rh, s * R_RIM], [zt, z_rim], color='#2c7fb8', lw=3)
        ax.plot([s * R_SH, 0], [z_rim, z_as], color='#2c7fb8', lw=3)
        if sl:
            ax.plot([s * R_RIM, s * R_RIM], [zt, z_rim], color='#bbb', lw=5)
    ax.plot([R_SH, R_RIM], [z_rim, z_rim], color='#e0a800', lw=3); ax.plot([-R_RIM, -R_SH], [z_rim, z_rim], color='#e0a800', lw=3)
    ax.add_patch(Rectangle((-ANT_D / 2, z_rim), ANT_D, ANT_H, fc='none', ec='k', hatch='//'))
    ax.text(ANT_D / 2 + 2, z_rim + ANT_H / 2, 'helix [GUESS size]', fontsize=9)
    ax.set_xlim(-55, 55); ax.set_ylim(-30, z_rim + ANT_H + 5); ax.grid(alpha=0.3)
    ax.set_title(f'Best overall (section, mm above the emitter): hole Ø{2 * rh}, cone {ab}°, tip {zt}, shadow {as_}°'
                 f'{", sleeve" if sl else ""}\nblue = mylar, yellow = diffuser cap, grey = diffusing sleeve', fontsize=10)
    fig.suptitle('User optic over the as-built head: Ø80 mirror cone + Ø27 shadow cone + diffuser cap '
                 '(target even to 125°, dark past 140°; quick estimate)', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = H.OUT / 'user_cone_sweep.png'; fig.savefig(out, dpi=65); print(out)
