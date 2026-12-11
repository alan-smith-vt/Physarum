"""GoPro photo time offset vs the lidar clock, by photo/lidar intensity agreement.

    python offset_sweep.py RUN_DIR PHOTOS_CSV PHOTO_DIR CALIB OUT.json [--n 60]

For n photos spread over the walk: local map = scans within +-4 s (run traj), z-buffered into a 1920x960
equirect at camera pose(t_photo + dt); score = NMI of photo grey vs lidar intensity on hit pixels.
Sweep dt in [-1.5, 1.5] s. Also returns a per-photo best dt (consistency check)."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

W, H = 960, 480


def read_tum(p):
    a = np.loadtxt(p)
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def T_I_C(calib):
    import sys
    sys.path.insert(0, r"C:\Users\Alan\TetherWork\rigsolve-clean2\repo\src")
    from rigsolve import io
    cal = json.loads(Path(calib).read_text())["results"]["T_lidar_camera"]
    TLC = np.eye(4); TLC[:3, :3] = R.from_quat(cal[3:7]).as_matrix(); TLC[:3, 3] = cal[:3]
    TIL = np.eye(4); TIL[:3, :3] = io.R_I_L(); TIL[:3, 3] = io.T_IL
    return TIL @ TLC


def level(Rc, up=np.array([0, 0, 1.0])):
    """The GoPro levels each photo to gravity: keep the camera's heading, vertical from gravity (as gopro_colorize_gpu)."""
    f = Rc[:, 2] - (Rc[:, 2] @ up) * up; f /= np.linalg.norm(f); y = -up; return np.c_[np.cross(y, f), y, f]


_PITCH = {}


def pose_pitch(path):
    """GPano PosePitchDegrees: roll is levelled by the GoPro, the pitch stays in the panorama (and is recorded)."""
    import re
    if path not in _PITCH:
        xm = Path(path).read_bytes()[:400000]; xm = xm[xm.find(b'<x:xmpmeta'):xm.find(b'</x:xmpmeta>')].decode('utf8', 'ignore')
        m = re.search(r'PosePitchDegrees[=>"]+([-0-9.]+)', xm); _PITCH[path] = float(m.group(1)) if m else 0.0
    return _PITCH[path]


def cam_rot(Rw, TIC, photo):
    return level(Rw @ TIC[:3, :3]) @ R.from_euler('x', pose_pitch(photo), degrees=True).as_matrix()


def project(Pc):
    """camera frame (x right, y down, z centre) -> equirect pixel, range."""
    r = np.linalg.norm(Pc, axis=1)
    lon = np.arctan2(Pc[:, 0], Pc[:, 2])
    lat = np.arcsin(np.clip(-Pc[:, 1] / np.maximum(r, 1e-9), -1, 1))
    u = ((lon / (2 * np.pi) + 0.5) * W).astype(np.int32) % W
    v = np.clip(((0.5 - lat / np.pi) * H).astype(np.int32), 0, H - 1)
    return u, v, r


def zbuf(u, v, r, val):
    idx = v * W + u
    o = np.lexsort((r, idx))
    idx, val, r = idx[o], val[o], r[o]
    first = np.r_[True, idx[1:] != idx[:-1]]
    return idx[first], val[first], r[first]


def edge_img(idx, r):
    """lidar depth-edge panorama: nearest depth per pixel, edges where log-depth jumps, blurred; and its support."""
    D = np.full(W * H, np.nan, np.float32); D[idx] = np.log(r); D = D.reshape(H, W)
    E = np.zeros((H, W), np.float32)
    for ax in (0, 1):
        d = np.abs(np.diff(D, axis=ax))
        d = np.nan_to_num(d, nan=0.0) > 0.08
        if ax == 0: E[1:] += d; E[:-1] += d
        else: E[:, 1:] += d; E[:, :-1] += d
    sup = cv2.dilate((~np.isnan(D)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return cv2.GaussianBlur(np.minimum(E, 1), (0, 0), 1.5), sup


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def nmi(a, b, bins=32):
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / h.sum(); pa = p.sum(1); pb = p.sum(0)
    def ent(x):
        x = x[x > 0]; return -(x * np.log(x)).sum()
    return (ent(pa) + ent(pb)) / ent(p.ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("photos"); ap.add_argument("pdir"); ap.add_argument("calib")
    ap.add_argument("out"); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--dts", default="-1.5,1.5,0.05")
    a = ap.parse_args()
    run = Path(a.run)
    t, p, q = read_tum(run / "traj.tum")
    sl = Slerp(t, R.from_quat(q))
    TIC = T_I_C(a.calib)
    rows = list(csv.DictReader(open(a.photos)))
    tp = np.array([float(r["lidar_s"]) for r in rows])
    ok = np.where((tp > t[0] + 5) & (tp < t[-1] - 5))[0]
    P = lambda x: np.stack([np.interp(x, t, p[:, c]) for c in range(3)], 1)
    yaw = np.unwrap(R.from_quat(q).as_euler("zyx")[:, 0])
    mov = (np.linalg.norm(P(tp + 0.5) - P(tp - 0.5), axis=1) > 0.4) |           (np.abs(np.interp(tp + 0.5, t, yaw) - np.interp(tp - 0.5, t, yaw)) > np.radians(10))
    ok = ok[mov[ok]]   # stationary photos carry no offset information
    pick = ok[np.linspace(0, len(ok) - 1, a.n).astype(int)]
    lo, hi, st = map(float, a.dts.split(","))
    dts = np.arange(lo, hi + 1e-9, st)
    S = np.zeros((len(pick), len(dts))); S2 = np.zeros_like(S)
    for k, i in enumerate(pick):
        ti = tp[i]
        js = np.where(np.abs(t - ti) < 6.0)[0]
        pts = []
        for j in js:
            s = np.load(run / "scans" / f"{j}.npy")
            pw = s[:, :3] @ R.from_quat(q[j]).as_matrix().T + p[j]
            pts.append(np.c_[pw, s[:, 3]])
        M = np.concatenate(pts)
        img = cv2.imread(str(Path(a.pdir) / rows[i]["file"]), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        g = np.hypot(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1))
        G = cv2.GaussianBlur(np.minimum(g / (np.percentile(g, 95) + 1e-6), 1), (0, 0), 1.5)
        valid = np.ones((H, W), bool)
        for mf in (Path(a.pdir).parent / d / (Path(rows[i]["file"]).stem + ".png") for d in ("gopro_masks", "gopro_masks_sky")):
            if mf.exists():
                valid &= cv2.resize((cv2.imread(str(mf), 0) > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) == 0
        img = img.ravel()
        for m, dt in enumerate(dts):
            tc = ti + dt
            Rw = sl([tc]).as_matrix()[0]
            pw = np.array([np.interp(tc, t, p[:, c]) for c in range(3)])
            Rwc = cam_rot(Rw, TIC, Path(a.pdir) / rows[i]["file"]); pc = pw + Rw @ TIC[:3, 3]
            Pc = (M[:, :3] - pc) @ Rwc
            keep = np.linalg.norm(Pc, axis=1) > 0.6
            u, v, r = project(Pc[keep])
            idx, val, _ = zbuf(u, v, r, M[keep, 3])
            S[k, m] = nmi(np.log1p(val), img[idx])
            idx2, _, r2 = zbuf(u, v, r, r)
            E, sup = edge_img(idx2, r2)
            sel = sup & valid
            S2[k, m] = ncc(E[sel], G[sel])
        print(k, rows[i]["file"], f"best dt nmi {dts[S[k].argmax()]:+.2f} edge {dts[S2[k].argmax()]:+.2f}", flush=True)
    np.savez(Path(a.out).with_suffix(".npz"), S=S, S2=S2, dts=dts, files=[rows[i]["file"] for i in pick])
    Sn = (S2 - S2.mean(1, keepdims=True)) / (S2.std(1, keepdims=True) + 1e-12)   # edge score is the primary one
    tot = Sn.mean(0)
    best = dts[np.argmax(S2, 1)]
    res = dict(dts=dts.tolist(), score=tot.tolist(), best_dt=float(dts[tot.argmax()]),
               per_photo=[dict(file=rows[i]["file"], t=float(tp[i]), best=float(b)) for i, b in zip(pick, best)],
               per_photo_median=float(np.median(best)), per_photo_mad=float(np.median(np.abs(best - np.median(best)))))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("global best dt", res["best_dt"], "per-photo median", res["per_photo_median"], "MAD", res["per_photo_mad"])


if __name__ == "__main__":
    main()
