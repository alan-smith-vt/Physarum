"""Fit of the loose things in the one-piece power box: fuse drop-in, wire routes and lengths, nuts, section strength.
    python -m designs.light_power_box_mono_check"""
import numpy as np
from designs import light_power_box as P, light_power_box_mono as M, light_power_box_parts as Q

rng = np.random.default_rng(1)


def hits(pts):
    return sum(bool(M.mono(np.array([[a]]), float(b), np.array([[c]])).any()) for a, b, c in pts)


def box_pts(x0, x1, y0, y1, z0, z1, n=6000):
    return rng.uniform((x0, y0, z0), (x1, y1, z1), (n, 3))


if __name__ == '__main__':
    F, y0, zf, cy = P.FUX, P.FUY, P.ZF, P.FUY + P.FU_T / 2
    print('fuse straight down from above, 34 x 16: hits', hits(box_pts(F + 8, F + 42, y0, y0 + P.FU_T, zf + .1, P.ZB + 1)))
    print('   its wire boots (7.2): hits', hits(box_pts(F, F + 8, cy - 3.6, cy + 3.6, zf + 5.4, P.ZB + 1, 2500)), hits(box_pts(F + 42, F + 49, cy - 3.6, cy + 3.6, zf + 5.4, zf + 12.6, 2500)))
    lid = [(a, b, P.ZB + 1) for a, b, _ in box_pts(F + 8, F + 42, y0, y0 + P.FU_T, 0, 1, 2000)]
    print('   lid cutout: hits', sum(bool(P.bay_cover(np.array([[a]]), np.array([[b]]), c).any()) for a, b, c in lid))
    B = Q.build()
    for n, r, real in (('w_red', 2.2, 85), ('w_red2', 1.9, 130), ('w_blk', 2.0, None)):
        t = B[n][4]; c = t[2::4].reshape(-1, 3, 3)[:, 0]            # cylinder start centres
        c = c[np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > 1e-6]]; L = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        q = np.concatenate([c + r * np.array(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))])
        bad = [tuple(a.round(0)) for a in q if hits([a])]
        print(f'{n}: route {L:.0f} mm' + (f', real {real}' if real else ''), '| touches the box at', len(bad), 'of', len(q), 'points', bad[:4])
    # nuts: 5.3 x 5.3 x 2.2 must fit anywhere in its pocket with 0.35 growth per face, and not turn
    print(f'nut pockets {M.NW:.1f} x {M.NLO + M.NHI:.1f} x {M.NT:.1f}: with 0.25 mm growth per face and 0.5 sag {M.NW - .5:.1f} x {M.NLO + M.NHI - .75:.1f} x {M.NT - .5:.1f} for a 5.3 x 5.3 x 2.2 nut; turning needs {5.3 * 2 ** .5:.1f}')
    tops = [(c, P.ZD - 1.6) for c in P.FR_BOSS] + [(c, P.ZW - 2.2) for c in P.COV_HOLES] + [(c, P.ZB - 2.0) for c in P.BAY_HOLES]
    print('nut seats blocked:', [i for i, (c, z) in enumerate(tops) if hits(box_pts(c[0] - 2.9, c[0] + 2.9, c[1] - 2.8, c[1] + 3.4, z - 2.7, z - .1, 800))])
    h = .25; y = np.arange(M.Y0 + .1, M.Y1, h); z = np.arange(M.Z0 + .1, M.ZW, h); worst = []
    for x in np.arange(-1, 139, 1.0):                                # bending about y (box and adapter side folding toward each other)
        s = np.stack([np.broadcast_to(M.mono(np.array([[x]]), float(b), z[:, None]), (z.size, 1))[:, 0] for b in y]); a = s.sum(0)
        zb = (a * z).sum() / a.sum(); worst.append(((a * (z - zb) ** 2).sum() * h * h / max(z[a > 0].max() - zb, zb - z[a > 0].min()), x))
    print('weakest section: %.0f mm3 at x %.0f (flat box joint was 291-310)' % min(worst))
