"""Quick sweep: mirror-cone sizes over the as-built light head (AXP90 cooler + backplate window), 2026-12-19.

Same idea and tunnel score as light_cone_sketch.py (October), with the source and blocker swapped for the real head:
  - source: Lambertian 30 mm CXB3590 disc, refracted through the 1 mm glass, clipped by the 25 x 30 backplate window
    (both faces of the 2.5 mm plate); rays start at the window's top face (5.2 mm above the emitter);
  - blocker: the cooler as a 95 x 94.5 box whose top is the backplate top (5.2 mm above the emitter, studs ignored):
    any ray heading down that is still over that footprint when it reaches that height is lost;
  - optic: truncated mirror cone, tip down, floating (no supports modelled): hole r_hole at z_tip, opening at alpha
    from the axis to the rim R_rim. Hole flux -> opal diffuser on top (Lambertian up, CHAMBER efficiency), mirror
    REFL, everything else passes under the rim.
Score: std/mean of illuminance over the lining + bed of two tunnel bores (light_cone_sketch.py's TUNNELS), lamp
vertical. Also reported: the fraction of LED flux that leaves the head at all (efficiency).
Heights are mm above the emitter surface. Numbers are a quick estimate for sizing, not a design.

    python light_cone_head_sweep.py -> light_head_renders/cone_sweep.png
"""
from itertools import product
import os
from pathlib import Path
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

os.environ.setdefault('CUPY_ACCELERATORS', '')    # CuPy's CUB reductions fail to compile here (2026-12-19)
try:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        import cupy as xp
        xp.zeros(1).sum()
except Exception:
    xp = np

OUT = Path(__file__).resolve().parent / 'light_head_renders'
LES_R = 15.0
WIN = (12.5, 15.0)                     # window half-sizes [USER]
Z_GLASS0, Z_GLASS1, Z_WIN1 = 1.7, 2.7, 5.2     # above the emitter: glass bottom/top, backplate top
N_GLASS = 1.47
BOX = (47.5, 47.25, 5.2, -37.1)        # cooler half-x, half-y, top z, bottom z (fan face)
REFL, CHAMBER = 0.90, 0.70
N_SEARCH, N_FINAL = 150_000, 2_000_000
BINS = np.linspace(-1, 1, 61); BC = 0.5 * (BINS[1:] + BINS[:-1])
TUNNELS = ((6.0, 1.0, 2.0), (9.0, 1.5, 2.0)); HALF_L = 4.0


def to_np(a):
    return a.get() if xp is not np else a


def emit(n, seed=1):
    """Rays leaving the window's top face: origins there, directions unchanged by the flat glass."""
    g = xp.random.default_rng(seed)
    r = LES_R * xp.sqrt(g.random(n)); ph = 2 * np.pi * g.random(n)
    st = xp.sqrt(g.random(n)); ps = 2 * np.pi * g.random(n)
    ct = xp.sqrt(1 - st ** 2); ux, uy = xp.cos(ps), xp.sin(ps)
    ta, tg = st / ct, xp.tan(xp.arcsin(st / N_GLASS))
    x0, y0 = r * xp.cos(ph), r * xp.sin(ph)

    def lat(z):
        return ta * min(z, Z_GLASS0) + tg * min(max(z - Z_GLASS0, 0), Z_GLASS1 - Z_GLASS0) + ta * max(z - Z_GLASS1, 0)
    ok = xp.ones(n, bool)
    for z in (Z_GLASS1, Z_WIN1):
        d = lat(z); ok &= (xp.abs(x0 + ux * d) < WIN[0]) & (xp.abs(y0 + uy * d) < WIN[1])
    d = lat(Z_WIN1)
    O = xp.stack([x0 + ux * d, y0 + uy * d, xp.full(n, Z_WIN1)], 1)[ok]
    D = xp.stack([st * ux, st * uy, ct], 1)[ok]
    return O, D, g, float(ok.mean())


def trace(O, D, g, alpha, z_tip, r_hole, R_rim):
    ta = np.tan(np.radians(alpha)); z_top = z_tip + (R_rim - r_hole) / ta
    ox, oy, oz, dx, dy, dz = O[:, 0], O[:, 1], O[:, 2], D[:, 0], D[:, 1], D[:, 2]
    k = r_hole - z_tip * ta                                   # cone radius = k + z ta
    kk = k + oz * ta
    a = dx ** 2 + dy ** 2 - (dz * ta) ** 2
    b = 2 * (ox * dx + oy * dy - kk * dz * ta)
    c = ox ** 2 + oy ** 2 - kk ** 2
    disc = b ** 2 - 4 * a * c; sq = xp.sqrt(xp.maximum(disc, 0))
    t = xp.full(len(O), xp.inf)
    for s in (-1, 1):
        ti = (-b + s * sq) / (2 * a); zi = oz + ti * dz
        okk = (disc >= 0) & (ti > 1e-6) & (zi >= z_tip) & (zi <= z_top) & (k + zi * ta > 0)
        t = xp.where(okk & (ti < t), ti, t)
    hit = xp.isfinite(t)
    th = (z_tip - oz) / dz
    hole = ~hit & (xp.hypot(ox + th * dx, oy + th * dy) < r_hole)
    p = O + xp.where(hit, t, 0)[:, None] * D
    rad = xp.maximum(xp.hypot(p[:, 0], p[:, 1]), 1e-9); al = np.arctan(ta)
    nrm = xp.stack([np.cos(al) * p[:, 0] / rad, np.cos(al) * p[:, 1] / rad, xp.full(len(p), -np.sin(al))], 1)
    dr = D - 2 * (D * nrm).sum(1)[:, None] * nrm
    down = dr[:, 2] < 0
    tb = (BOX[2] - p[:, 2]) / xp.where(down, dr[:, 2], -1.0)
    lost = hit & down & (xp.abs(p[:, 0] + tb * dr[:, 0]) < BOX[0]) & (xp.abs(p[:, 1] + tb * dr[:, 1]) < BOX[1])
    zdif = xp.sqrt(g.random(len(O)))
    zout = xp.where(hit, dr[:, 2], xp.where(hole, zdif, dz))
    w = xp.where(hit, xp.where(lost, 0.0, REFL), xp.where(hole, CHAMBER, 1.0))
    path = xp.where(hit, xp.where(lost, 3, 1), xp.where(hole, 2, 0))
    return zout, w, path, z_top


def intensity(z, w, n_emitted):
    h, _ = xp.histogram(z, xp.asarray(BINS), weights=w)
    return to_np(h) / (n_emitted / len(BC))


def tunnel_points(D, bed, cam, n_phi=180, n_x=33):
    R = D / 2; yb = -R + bed; yc = yb + cam
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False); yy, zz = R * np.sin(phi), R * np.cos(phi)
    keep = yy > yb; xs = np.linspace(-HALF_L, HALF_L, n_x)
    X, P = np.meshgrid(xs, np.arange(keep.sum()))
    lin = np.stack([X.ravel(), zz[keep][P.ravel()], yy[keep][P.ravel()] - yc], 1)
    nl = -np.stack([np.zeros(lin.shape[0]), zz[keep][P.ravel()], yy[keep][P.ravel()]], 1) / R
    hw = np.sqrt(R ** 2 - yb ** 2)
    X, Z = np.meshgrid(xs, np.linspace(-hw, hw, 41))
    bed_p = np.stack([X.ravel(), Z.ravel(), np.full(X.size, yb - yc)], 1)
    feet = np.hypot(bed_p[:, 0], bed_p[:, 1]) > 1.0
    return np.concatenate([lin, bed_p[feet]]), np.concatenate([nl, np.tile([0, 0, 1.0], (feet.sum(), 1))])


TPTS = [tunnel_points(*t) for t in TUNNELS]


def tunnel_cv(I):
    out = []
    for pts, nrm in TPTS:
        d = np.linalg.norm(pts, axis=1); u = pts / d[:, None]
        E = np.interp(u[:, 2], BC, I) * np.clip(-(u * nrm).sum(1), 0, 1) / d ** 2
        out.append(np.std(E) / np.mean(E))
    return float(np.mean(out))


if __name__ == '__main__':
    t0 = time.time()
    O, D, G, f_win = emit(N_SEARCH * 2)
    n_em = N_SEARCH * 2
    grid = [c for c in product([70, 73, 76, 78, 80, 82, 84], [10, 15, 20, 25, 30, 40, 50, 60], [14, 17, 20, 24, 28],
                               [40, 45, 50, 55, 60]) if c[3] > c[2] + 5]
    res = []
    for cand in grid:
        z, w, path, ztop = trace(O, D, G, *cand)
        res.append((tunnel_cv(intensity(z, w, n_em)), float(w.sum()) / n_em, ztop, cand))
    print(f'{len(grid)} cones x {len(O):,} rays ({"GPU" if xp is not np else "CPU"}): {time.time() - t0:.1f} s; '
          f'window passes {f_win:.1%}')
    I0 = intensity(D[:, 2], xp.ones(len(D)), n_em)
    print(f'no optic: tunnel CV {tunnel_cv(I0):.2f}, out {f_win:.0%}')

    # picks: the October cone as it is, the best per rim size, and the best with the tip lifted to 40+
    oct_c = (78, 12, 14, 50)
    z, w, _, ztop = trace(O, D, G, *oct_c)
    picks = [(tunnel_cv(intensity(z, w, n_em)), float(w.sum()) / n_em, ztop, oct_c)]
    for sel in ((lambda c: c[3] == 40), (lambda c: c[3] == 50), (lambda c: c[3] == 60), (lambda c: c[1] >= 40)):
        b = min((r for r in res if sel(r[3])), key=lambda r: r[0])
        if b not in picks:
            picks.append(b)
    print('picks (October first):')
    for cv, eff, ztop, (al, zt, rh, rr) in picks:
        print(f'  alpha {al:2d}  tip {zt:2d}  hole Ø{2 * rh:2d}  rim Ø{2 * rr:3d}  top {ztop:5.1f}  ->  CV {cv:.2f}, '
              f'out {eff:.0%}')

    # final traces of the picks for the figure
    O2, D2, G2, _ = emit(N_FINAL, seed=2)
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_axes([0.03, 0.08, 0.45, 0.84]); ax.set_aspect('equal')
    ax.add_patch(Rectangle((-BOX[0], BOX[3]), 2 * BOX[0], BOX[2] - BOX[3], fc='#444', ec='k'))
    ax.text(0, -18, 'AXP90 cooler + fan\n(top = backplate)', ha='center', color='w', fontsize=10)
    ax.add_patch(Rectangle((-LES_R, -0.5), 2 * LES_R, 0.5, fc='#f1c40f', ec='k'))
    ax.add_patch(Rectangle((-26.5, 2.7), 26.5 - WIN[0], 2.5, fc='k')); ax.add_patch(Rectangle((WIN[0], 2.7), 14, 2.5, fc='k'))
    ax2 = fig.add_axes([0.55, 0.12, 0.42, 0.78])
    ax2.plot(np.degrees(np.arcsin(BC)), I0, 'k--', label=f'no optic (CV {tunnel_cv(I0):.2f})')
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(picks)))
    for col, (cv, eff, ztop, (al, zt, rh, rr)) in zip(cols, picks):
        k = rh - zt * np.tan(np.radians(al))
        for s in (-1, 1):
            ax.plot([s * rh, s * rr], [zt, ztop], color=col, lw=3)
        ax.plot([-rr, rr], [ztop + 1.5, ztop + 1.5], color=col, lw=1, ls=':')
        z, w, _, _ = trace(O2, D2, G2, al, zt, rh, rr)
        ax2.plot(np.degrees(np.arcsin(BC)), intensity(z, w, N_FINAL), color=col, lw=2,
                 label=f'top {ztop:.0f}: {al}°, tip {zt}, hole Ø{2 * rh}, rim Ø{2 * rr} (CV {cv:.2f}, out {eff:.0%})')
    ax.set_xlim(-110, 110); ax.set_ylim(-40, max(60, max(p[2] for p in picks) + 10)); ax.grid(alpha=0.3)
    ax.set_title('October cone (darkest) and the best per rim size / lifted tip; section, mm above the emitter;\n'
                 'dotted = diffuser', fontsize=12)
    ax2.set_xlabel('elevation (deg; + up, - down)'); ax2.set_ylabel('intensity (1 = all LED flux isotropic)')
    ax2.axvline(0, color='#999', lw=0.8); ax2.grid(alpha=0.3); ax2.legend(fontsize=9, loc='upper left')
    ax2.set_title('Intensity against elevation, lamp vertical', fontsize=12)
    fig.suptitle('Mirror cone sweep over the as-built head: window source, cooler blocks downward light '
                 '(quick sizing estimate)', fontsize=14)
    out = OUT / 'cone_sweep.png'; fig.savefig(out, dpi=75); print(out)
