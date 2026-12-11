"""Independent-ish validation of GT poses (orchestrator check 2): raw Livox scans at times BETWEEN GT keyframes
(t_k + 0.25 s and t_k + 0.75 s, 0.1 s each; about 90% of these points were never in the ICP's random sample, and the
times are not keyframe times), placed with (a) the GT trajectory interpolated between two consecutive valid GT
keyframes, (b) each solution after the same rigid fit the scorer uses (gauge fit on the window). Residual: point-to-plane
distance to the Leica cloud (tiled index with normals, planar points only).
    python tools/gt/validate_gt.py <gt_dir> <session> <gt_idx.npz> <r_il meta.json> --win 732,1033 --win ... name=traj ..."""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_lib import Traj, SubMapper, r_il_from_meta  # noqa: E402
from gt_icp import GT  # noqa: E402
from score_traj import read_gt, umeyama  # noqa: E402


class CorrTraj:
    """T(t) = D(t) base(t), D interpolated (slerp + linear) between keyframe corrections."""
    def __init__(self, base, tk, Dk):
        from scipy.spatial.transform import Rotation, Slerp
        self.base, self.tk, self.Dk = base, tk, Dk
        self.sl = Slerp(tk, Rotation.from_matrix(Dk[:, :3, :3]))

    def at(self, tq):
        tq = np.clip(tq, self.tk[0], self.tk[-1])
        R, p = self.base.at(tq)
        RD = self.sl(tq).as_matrix()
        pD = np.stack([np.interp(tq, self.tk, self.Dk[:, i, 3]) for i in range(3)], -1)
        return np.einsum('nij,njk->nik', RD, R), np.einsum('nij,nj->ni', RD, p) + pD


def residuals(P, gt):
    lo, hi = P.min(0) - 0.5, P.max(0) + 0.5
    idx = gt.crop(lo, hi)
    G, N, pl = gt.x[idx].astype(float), gt.n[idx].astype(float), gt.pl[idx].astype(float)
    d, j = cKDTree(G).query(P, distance_upper_bound=0.3, workers=-1)
    ok = np.isfinite(d)
    ok[ok] &= pl[j[ok]] > 0.3
    r = np.full(len(P), np.inf)
    r[ok] = np.abs(np.einsum('ij,ij->i', P[ok] - G[j[ok]], N[j[ok]]))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gt_dir'); ap.add_argument('session'); ap.add_argument('gt_idx'); ap.add_argument('meta')
    ap.add_argument('sols', nargs='+')
    ap.add_argument('--win', action='append', required=True)
    ap.add_argument('--every', type=int, default=3, help='use every Nth valid keyframe pair')
    ap.add_argument('--base', default='PG', help='solution whose 20 Hz motion carries the GT between keyframes')
    a = ap.parse_args()
    sm = SubMapper(a.session, r_il_from_meta(a.meta))
    gt = GT(a.gt_idx)
    t, Tg, _ = read_gt(os.path.join(a.gt_dir, 'gt_keyframes.csv'))
    t_ref = json.load(open(os.path.join(a.gt_dir, 'manifest.json')))['t_first']
    # GT "trajectory" only between consecutive valid keyframes (1 s apart)
    gtum = os.path.join(a.gt_dir, 'gt_traj.tum')
    gtr = Traj(gtum)
    sols = dict(s.split('=', 1) for s in a.sols)
    res = {}
    for w in a.win:
        w0, w1 = (float(x) for x in w.split(','))
        m = (t - t_ref >= w0) & (t - t_ref <= w1)
        tw = t[m]
        pairs = [k for k in range(len(tw) - 1) if 0.9 < tw[k + 1] - tw[k] < 1.1][::a.every]
        times = np.array([tw[k] + o for k in pairs for o in (0.25, 0.75)])
        out = {}
        # GT between keyframes: interpolate the slowly varying correction D_k = T_gt(t_k) T_sol(t_k)^-1 and apply it
        # to the 20 Hz high-frequency motion of a base solution (--base); linear pose interpolation over 1 s is not fair.
        base = Traj(sols[a.base])
        Dk = Tg[m] @ np.linalg.inv(base.T(tw))
        placers = {'GT': (CorrTraj(base, tw, Dk), np.eye(4))}
        for n, p in sols.items():
            tr = Traj(p)
            Ts = tr.T(tw)
            R, tt = umeyama(Ts[:, :3, 3], Tg[m][:, :3, 3])
            Gf = np.eye(4); Gf[:3, :3] = R; Gf[:3, 3] = tt
            placers[n] = (tr, Gf)
        allr = {n: [] for n in placers}
        for tc in times:
            tp, xl = sm.lidar(tc - 0.05, tc + 0.05, stride=3)
            for n, (tr, Gf) in placers.items():
                P = sm.world(tr, tp, xl, Gf)
                allr[n].append(residuals(P, gt))
        for n, rs in allr.items():
            r = np.concatenate(rs)
            fin = np.isfinite(r)
            rr = r[fin]
            out[n] = dict(n=int(len(r)), matched=float(fin.mean()), med_mm=float(np.median(rr) * 1e3),
                          p90_mm=float(np.percentile(rr, 90) * 1e3), within_2cm=float((r < 0.02).mean()), within_5cm=float((r < 0.05).mean()))
        res[w] = dict(n_scans=len(times), **out)
        print(f'window {w} s: {len(times)} held-out scans')
        for n, v in out.items():
            print(f"  {n:<8} matched {v['matched']:.3f}  |r| med {v['med_mm']:.1f} mm  p90 {v['p90_mm']:.1f}  <2cm {v['within_2cm']:.3f}  <5cm {v['within_5cm']:.3f}")
    json.dump(res, open(os.path.join('work', 'validate_' + os.path.basename(a.gt_dir.rstrip('/\\')) + '.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
