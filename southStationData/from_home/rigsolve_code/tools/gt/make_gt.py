"""Combine two GT ICP runs (different init solutions) into gt_v<N>: gt_keyframes.csv, gt_traj.tum, manifest.json.
    python tools/gt/make_gt.py <runA.npz> <runB.npz> <out_dir> --gt-pco PATH [--min-overlap 0.6] [--max-cond 100]
           [--min-eig-t 0.02] [--min-eig-r 0.3] [--agree-mm 10] [--agree-mdeg 50] [--zones zones.csv]
Format: board proposal home:7317 (approved home:7326). The pose written is run A's (B is the cross-check).
sd_*: formal sigma^2 H^-1 (inliers |r| < 3 cm), scaled by one factor per dataset so that its median equals the
median empirical jitter of the GT corrections (robust sd of the second difference of dT over consecutive valid
keyframes / sqrt(6)); the factor is in the manifest."""
import argparse
import json
import os
import subprocess

import numpy as np
from scipy.spatial.transform import Rotation as Ro

COLS = ['kf', 't', 'fe_row', 'valid', 'reason', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'fitness', 'overlap', 'rmse_mm',
        'res_med_mm', 'cond', 'min_eig_t', 'min_eig_r', 'sd_x_mm', 'sd_y_mm', 'sd_z_mm', 'sd_rx_mdeg', 'sd_ry_mdeg', 'sd_rz_mdeg',
        'agree_t_mm', 'agree_r_mdeg', 'init_a', 'init_b']


def res_med(h):
    """median |r| (mm) from the 40-bin histogram over -0.1..0.1 m."""
    c = np.linspace(-0.1, 0.1, 41)
    mid = np.abs(0.5 * (c[1:] + c[:-1]))
    o = np.argsort(mid)
    cs = np.cumsum(h[o])
    if cs[-1] <= 0:
        return np.nan
    return 1e3 * mid[o][np.searchsorted(cs, cs[-1] / 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('out')
    ap.add_argument('--gt-pco', required=True)
    ap.add_argument('--min-overlap', type=float, default=0.6)
    ap.add_argument('--max-cond', type=float, default=100)
    ap.add_argument('--min-eig-t', type=float, default=0.02)
    ap.add_argument('--min-eig-r', type=float, default=0.3)
    ap.add_argument('--agree-mm', type=float, default=10)
    ap.add_argument('--agree-mdeg', type=float, default=50)
    ap.add_argument('--zones', help='csv cx,cy,cz,radius,reason: keyframes inside are gt_inconsistent')
    ap.add_argument('--coarse')
    ap.add_argument('--gt-sparse', help='coarse GT cloud .npy: keyframes with < 200 GT points within 3 m (plan) are no_gt')
    ap.add_argument('--provisional', action='store_true')
    ap.add_argument('--min-run', type=int, default=0, help='valid runs shorter than this many consecutive keyframes -> isolated')
    ap.add_argument('--r-il-note', default='')
    ap.add_argument('--jump-mm', type=float, default=50, help='median change of the correction vs keyframes k+-1..3 at k''s sub-map centre')
    ap.add_argument('--jump-mdeg', type=float, default=300)
    ap.add_argument('--max-rot-deg', type=float, default=5, help='absolute rotation of the correction (coarse frame)')
    a = ap.parse_args()
    A, B = np.load(a.a), np.load(a.b)
    assert (A['row'] == B['row']).all()
    K = len(A['row'])
    TA, TB = A['Tgt'], B['Tgt']
    D = np.linalg.inv(TA) @ TB
    agree_t = 1e3 * np.linalg.norm(D[:, :3, 3], axis=1)
    okD = np.isfinite(D).all((1, 2))
    agree_r = np.full(K, np.nan)
    agree_r[okD] = 1e3 * np.degrees(np.linalg.norm(Ro.from_matrix(D[okD, :3, :3]).as_rotvec(), axis=1))
    H = A['H']
    nin = A['frac_inl'] * A['n']
    eig_t = np.full(K, np.nan); eig_r = np.full(K, np.nan); cond = np.full(K, np.nan)
    cov = np.full((K, 6, 6), np.nan)
    for k in range(K):
        if not A['ok'][k] or not np.isfinite(H[k]).all() or nin[k] < 50:
            continue
        et, er = np.linalg.eigvalsh(H[k][:3, :3]), np.linalg.eigvalsh(H[k][3:, 3:])
        eig_t[k], eig_r[k] = et[0] / nin[k], er[0] / nin[k]
        cond[k] = max(et[2] / max(et[0], 1e-12), er[2] / max(er[0], 1e-12))
        cov[k] = A['rmse'][k] ** 2 * np.linalg.pinv(H[k])
    reason = np.array([''] * K, dtype=object)
    reason[~(A['ok'] & B['ok'])] = 'no_data'
    zone = np.zeros(K, bool)
    if a.zones:
        Z = np.genfromtxt(a.zones, delimiter=',', names=True, dtype=None, encoding=None)
        for z in np.atleast_1d(Z):
            zone |= np.linalg.norm(TA[:, :3, 3] - np.array([z['cx'], z['cy'], z['cz']]), axis=1) < z['radius']
    if a.gt_sparse:
        from scipy.spatial import cKDTree
        g = np.load(a.gt_sparse)[::4]
        tree = cKDTree(g[:, :2])
        P = np.where(np.isfinite(TA[:, :3, 3]), TA[:, :3, 3], 1e9)
        nb = np.array([len(x) for x in tree.query_ball_point(P[:, :2], 3.0)])
        reason[(nb < 200) & (reason == '')] = 'no_gt'
    dTa, Ca = A['dT'], A['C']
    jump_t = np.full(K, np.inf); jump_r = np.full(K, np.inf); rot_abs = np.full(K, np.inf)
    for k in range(K):
        if not np.isfinite(dTa[k]).all():
            continue
        rot_abs[k] = np.degrees(np.linalg.norm(Ro.from_matrix(dTa[k][:3, :3]).as_rotvec()))
        jt, jr = [], []
        for j in range(max(0, k - 3), min(K, k + 4)):
            if j == k or not np.isfinite(dTa[j]).all() or A['overlap'][j] < a.min_overlap:
                continue
            pk = dTa[k][:3, :3] @ Ca[k] + dTa[k][:3, 3]
            pj = dTa[j][:3, :3] @ Ca[k] + dTa[j][:3, 3]
            jt.append(1e3 * np.linalg.norm(pk - pj))
            jr.append(1e3 * np.degrees(np.linalg.norm(Ro.from_matrix(dTa[j][:3, :3].T @ dTa[k][:3, :3]).as_rotvec())))
        if jt:
            jump_t[k], jump_r[k] = np.median(jt), np.median(jr)
    for k in range(K):
        if reason[k]:
            continue
        if A['overlap'][k] < a.min_overlap:
            reason[k] = 'low_overlap'
        elif not (eig_t[k] >= a.min_eig_t and eig_r[k] >= a.min_eig_r and cond[k] <= a.max_cond):
            reason[k] = 'degenerate'
        elif not (agree_t[k] <= a.agree_mm and agree_r[k] <= a.agree_mdeg):
            reason[k] = 'init_disagree'
        elif jump_t[k] > a.jump_mm or jump_r[k] > a.jump_mdeg or rot_abs[k] > a.max_rot_deg:
            reason[k] = 'jump'
        elif zone[k]:
            reason[k] = 'gt_inconsistent'
    valid = reason == ''
    if a.min_run:
        edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
        for s0, s1 in zip(edges[::2], edges[1::2]):
            if s1 - s0 < a.min_run:
                reason[s0:s1] = 'isolated'
        valid = reason == ''
    # empirical jitter of the correction over consecutive valid keyframes -> sd scale
    dT = A['dT']
    idx = np.flatnonzero(valid)
    trip = idx[1:-1][(np.diff(idx)[:-1] == 1) & (np.diff(idx)[1:] == 1)]
    C = A['C']

    def corr_at(k):                      # correction evaluated at the keyframe's own sub-map centre (lever-free)
        return dT[k][:3, :3] @ C[k] + dT[k][:3, 3] - C[k]
    sec = np.array([corr_at(k - 1) - 2 * corr_at(k) + corr_at(k + 1) for k in trip]) if len(trip) else np.zeros((0, 3))
    emp = 1.4826 * np.median(np.abs(sec - np.median(sec, 0)), 0) / np.sqrt(6) if len(sec) else np.full(3, np.nan)
    form = np.sqrt(np.array([np.diag(c)[:3] for c in cov[idx]])) if len(idx) else np.zeros((0, 3))
    scale = float(np.median(np.linalg.norm(emp)) / max(np.median(np.linalg.norm(form, axis=1)), 1e-12)) if len(idx) else np.nan
    scale = max(scale, 1.0)
    os.makedirs(a.out, exist_ok=True)
    q = np.full((K, 4), np.nan)
    okT = np.isfinite(TA).all((1, 2))
    q[okT] = Ro.from_matrix(TA[okT, :3, :3]).as_quat()
    with open(os.path.join(a.out, 'gt_keyframes.csv'), 'w') as f:
        f.write(','.join(COLS) + '\n')
        for k in range(K):
            sd = np.sqrt(np.clip(np.diag(cov[k]), 0, None)) * scale if np.isfinite(cov[k]).all() else np.full(6, np.nan)
            v = [k, f"{A['t'][k]:.9f}", int(A['row'][k]), int(valid[k]), reason[k],
                 *[f'{x:.6f}' for x in TA[k, :3, 3]], *[f'{x:.9f}' for x in q[k]],
                 f"{A['frac_inl'][k]:.4f}", f"{A['overlap'][k]:.4f}", f"{A['rmse'][k] * 1e3:.2f}", f"{res_med(A['res_hist'][k]):.2f}",
                 f'{cond[k]:.1f}', f'{eig_t[k]:.4f}', f'{eig_r[k]:.3f}',
                 *[f'{x * 1e3:.2f}' for x in sd[:3]], *[f'{np.degrees(x) * 1e3:.1f}' for x in sd[3:]],
                 f'{agree_t[k]:.2f}', f'{agree_r[k]:.1f}', os.path.basename(str(A['init'])), os.path.basename(str(B['init']))]
            f.write(','.join(str(x) for x in v) + '\n')
    np.savetxt(os.path.join(a.out, 'gt_traj.tum'), np.c_[A['t'][valid], TA[valid, :3, 3], q[valid]],
               fmt=['%.9f'] + ['%.6f'] * 3 + ['%.9f'] * 4)
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    except Exception:
        commit = None
    un, cn = np.unique(reason[~valid], return_counts=True)
    man = dict(gt_cloud=a.gt_pco, t_first=float(A['t_first']), frame='GT cloud frame; pose = T_W_I (IMU body -> GT)',
               coarse_T_ours_to_gt=np.asarray(A['Tc']).tolist(), coarse_file=a.coarse, init_a=str(A['init']), init_b=str(B['init']),
               thresholds=dict(jump_mm=a.jump_mm, jump_mdeg=a.jump_mdeg, max_rot_deg=a.max_rot_deg, min_overlap=a.min_overlap, max_cond=a.max_cond, min_eig_t=a.min_eig_t, min_eig_r=a.min_eig_r,
                               agree_mm=a.agree_mm, agree_mdeg=a.agree_mdeg, min_run=a.min_run), r_il=a.r_il_note,
               sd_scale=scale, empirical_jitter_mm=(emp * 1e3).tolist(), n_kf=int(K), n_valid=int(valid.sum()),
               invalid=dict(zip(un.tolist(), cn.tolist())), code_commit=commit, zones=a.zones, provisional=bool(a.provisional),
               overlap_definition='fraction of sub-map points within 0.1 m of a planar 0.1 m GT voxel (checker_poses.VoxMap)')
    json.dump(man, open(os.path.join(a.out, 'manifest.json'), 'w'), indent=1)
    print(json.dumps({k: man[k] for k in ['n_kf', 'n_valid', 'invalid', 'sd_scale', 'empirical_jitter_mm']}))


if __name__ == '__main__':
    main()
