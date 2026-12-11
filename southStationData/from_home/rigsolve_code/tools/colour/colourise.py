"""Colour a RigSolve cloud from the GoPro MAX2 photos: a port of the user's PSViewer
posewalk_toolkit/rig/fusion/gopro_colorize_gpu.py (same method and defaults) onto a RigSolve trajectory.

    python colourise.py CLOUD.ply NORMALS.npy TRAJ.tum FE_DIR PHOTOS_CSV PHOTO_DIR CALIB OUT.npz
                        [--dt 0.0] [--radius 60] [--zbuf-px 2048] [--max-points 40e6] [--time-weight 120]

CLOUD.ply: x y z intensity t scan (world frame of TRAJ; tiled_clean.py's cleaned_full.ply). NORMALS.npy from
normals.py (pointed at the scanner). Photo pose: TRAJ (IMU body) at photo time + dt, camera = T_I_L @ T_L_C
(io.R_I_L, io.T_IL, gopro-lidar-calib.json), then as the user's tool: roll levelled to gravity (the GoPro levels
its panoramas), pitch from the photo's XMP PosePitchDegrees. Per photo: candidates within --radius, z-buffer
(--zbuf-px wide) with the depth-edge skip, people/rig and sky masks, same side as the scanner (cos > 0.02);
score = dist / cos^2 (close and face-on wins), times (1 + |t_photo - t_point| / --time-weight) (prefer a photo
taken near the point's own scan time, so transients/moved objects get their own colour; 0 = off).
Writes OUT.npz: rgb (N,3) uint8 (190 grey = no photo saw it), photo (N,) int16 (index into PHOTOS_CSV, -1 none).
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, str(Path(__file__).parent))
from plyio import read_ply  # noqa: E402

T0 = time.time()


def say(stage, msg):
    print(f"[{stage}] {time.time() - T0:6.0f} s  {msg}", flush=True)


def T_I_C(calib):
    sys.path.insert(0, r"C:\Users\Alan\TetherWork\rigsolve-clean2\repo\src")
    from rigsolve import io
    cal = json.loads(Path(calib).read_text())["results"]["T_lidar_camera"]
    TLC = np.eye(4); TLC[:3, :3] = Rot.from_quat(cal[3:7]).as_matrix(); TLC[:3, 3] = cal[:3]
    TIL = np.eye(4); TIL[:3, :3] = io.R_I_L(); TIL[:3, 3] = io.T_IL
    return TIL @ TLC


def level(Rc, up=np.array([0, 0, 1.0])):
    """The GoPro levels each photo to gravity: keep the camera's heading, take vertical from gravity."""
    f = Rc[:, 2] - (Rc[:, 2] @ up) * up; f /= np.linalg.norm(f); y = -up; return np.c_[np.cross(y, f), y, f]


def pose_pitch(path):
    xm = Path(path).read_bytes()[:400000]; xm = xm[xm.find(b"<x:xmpmeta"):xm.find(b"</x:xmpmeta>")].decode("utf8", "ignore")
    m = re.search(r'PosePitchDegrees[=>"]+([-0-9.]+)', xm); return float(m.group(1)) if m else 0.0


def main():
    ap = argparse.ArgumentParser()
    for k in ("cloud", "normals", "traj", "fe", "photos", "pdir", "calib", "out"):
        ap.add_argument(k)
    ap.add_argument("--dt", type=float, default=0.0)
    ap.add_argument("--radius", type=float, default=60.0)
    ap.add_argument("--zbuf-px", type=int, default=2048)
    ap.add_argument("--max-points", type=float, default=40e6)
    ap.add_argument("--time-weight", type=float, default=120.0)
    ap.add_argument("--limit-photos", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"; ZW = a.zbuf_px; ZH = ZW // 2; RAD = a.radius
    pdir = Path(a.pdir); mdirs = [pdir.parent / "gopro_masks", pdir.parent / "gopro_masks_sky"]

    C = read_ply(a.cloud); N = len(C)
    Pn = np.stack([C["x"], C["y"], C["z"]], 1).astype(np.float64); o = Pn.mean(0)
    t0 = np.loadtxt(Path(a.fe) / "traj.tum", usecols=0)[0]
    tpt = C["t"].astype(np.float64) + t0                         # point time on the lidar clock
    NRMn = np.load(a.normals, mmap_mode="r")
    say("load", f"{N:,} points, normals {NRMn.shape}")

    T = np.loadtxt(a.traj); T = T[np.unique(T[:, 0], return_index=True)[1]]
    sl = Slerp(T[:, 0], Rot.from_quat(T[:, 4:8])); TIC = T_I_C(a.calib)
    photos = list(csv.DictReader(open(a.photos)))
    cams = []
    for k, ph in enumerate(photos):
        t = float(ph["lidar_s"]) + a.dt
        if not (T[0, 0] <= t <= T[-1, 0]):
            continue
        Rw = sl([t]).as_matrix()[0]; pw = np.array([np.interp(t, T[:, 0], T[:, c]) for c in (1, 2, 3)])
        R = level(Rw @ TIC[:3, :3]) @ Rot.from_euler("x", pose_pitch(pdir / ph["file"]), degrees=True).as_matrix()
        cams.append((k, ph["file"], t, R, pw + Rw @ TIC[:3, 3]))
    if a.limit_photos:
        cams = cams[:: max(1, len(cams) // a.limit_photos)]
    say("photos", f"{len(cams)} of {len(photos)} photos posed (dt {a.dt:+.3f} s)")

    RGB = np.full((N, 3), 190, np.uint8); PH = np.full(N, -1, np.int16)
    tiles = [np.arange(N)]
    while max(len(t) for t in tiles) > a.max_points:
        t = max(tiles, key=len); tiles.remove(t); ax = int(np.ptp(Pn[t, 0]) < np.ptp(Pn[t, 1])); m = np.median(Pn[t, ax])
        tiles += [t[Pn[t, ax] <= m], t[Pn[t, ax] > m]]
    for ti, tix in enumerate(tiles):
        P = torch.from_numpy((Pn[tix] - o).astype(np.float32)).to(dev)
        NRM = torch.from_numpy(np.asarray(NRMn[tix], np.float32)).to(dev)
        TP = torch.from_numpy(tpt[tix]).to(dev)
        rgb = torch.full((len(tix), 3), 190, dtype=torch.uint8, device=dev)
        best = torch.full((len(tix),), float("inf"), device=dev); pid = torch.full((len(tix),), -1, dtype=torch.int16, device=dev)
        lo, hi = Pn[tix, :2].min(0) - RAD, Pn[tix, :2].max(0) + RAD
        tc = [c for c in cams if lo[0] <= c[4][0] <= hi[0] and lo[1] <= c[4][1] <= hi[1]]
        say("tile", f"tile {ti + 1}/{len(tiles)}: {len(tix):,} points, {len(tc)} photos")
        tt0 = time.time()
        for j, (k, fn, tph, R, c) in enumerate(tc, 1):
            c_t = torch.tensor(c - o, dtype=torch.float32, device=dev); R_t = torch.tensor(R, dtype=torch.float32, device=dev)
            d = P - c_t; dist = torch.linalg.norm(d, dim=1)
            idx = torch.nonzero((dist < RAD) & (dist > 0.3)).squeeze(1)
            if len(idx) == 0:
                continue
            dist = dist[idx]; pc = d[idx] @ R_t
            b = pc / dist[:, None]; lon = torch.atan2(b[:, 0], b[:, 2]); lat = -torch.asin(b[:, 1].clamp(-1, 1))
            u = ((0.5 + lon / (2 * np.pi)) * ZW).long().clamp(0, ZW - 1); v = ((0.5 - lat / np.pi) * ZH).long().clamp(0, ZH - 1)
            zb = torch.full((ZH * ZW,), float("inf"), device=dev).scatter_reduce_(0, v * ZW + u, dist, "amin").view(ZH, ZW)
            zf = torch.where(torch.isinf(zb), torch.nan, zb); edge = torch.zeros_like(zb, dtype=torch.bool)
            for sh in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nb = torch.roll(zf, sh, dims=(0, 1)); edge |= (nb - zf).abs() > 0.08 * torch.fmin(nb, zf)
            tol = 0.05 + zb[v, u] * (0.03 + 4 * 2 * np.pi / ZW)
            vis = (dist <= zb[v, u] + tol) & ~edge[v, u]
            for md in mdirs:
                mf = md / (Path(fn).stem + ".png")
                if mf.exists():
                    pm = torch.from_numpy(cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE) > 0).to(dev); mh, mw = pm.shape
                    vis &= ~pm[((0.5 - lat / np.pi) * mh).long().clamp(0, mh - 1), ((0.5 + lon / (2 * np.pi)) * mw).long().clamp(0, mw - 1)]
            cosv = ((-d[idx]) * NRM[idx]).sum(1) / dist
            vis &= cosv > 0.02
            sc = dist / cosv.clamp(min=0.05) ** 2
            if a.time_weight > 0:
                sc = sc * (1 + (TP[idx] - tph).abs().float() / a.time_weight)
            better = vis & (sc < best[idx])
            if not bool(better.any()):
                continue
            img = torch.from_numpy(cv2.cvtColor(cv2.imread(str(pdir / fn)), cv2.COLOR_BGR2RGB)).to(dev)   # H x W x 3
            H, W = img.shape[:2]
            U = ((0.5 + lon[better] / (2 * np.pi)) * W).long().clamp(0, W - 1); Vv = ((0.5 - lat[better] / np.pi) * H).long().clamp(0, H - 1)
            sel = idx[better]; rgb[sel] = img[Vv, U]; best[sel] = sc[better]; pid[sel] = k
            if j % 50 == 0 or j == len(tc):
                el = time.time() - tt0
                say("photos", f"tile {ti + 1}/{len(tiles)}: {j}/{len(tc)}, {torch.isfinite(best).float().mean().item() * 100:.0f} % coloured, eta tile {el / j * (len(tc) - j):.0f} s")
        RGB[tix] = rgb.cpu().numpy(); PH[tix] = pid.cpu().numpy()
        del P, NRM, TP, rgb, best, pid; torch.cuda.empty_cache()
    cov = float((PH >= 0).mean())
    np.savez(a.out, rgb=RGB, photo=PH)
    meta = dict(cloud=a.cloud, traj=a.traj, dt=a.dt, radius=RAD, zbuf_px=ZW, time_weight=a.time_weight, n=N,
                coloured_share=cov, grey_share=1 - cov, photos_used=len(cams), dt_label="estimated" if a.dt else "EXIF, offset 0")
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1))
    say("done", f"{cov * 100:.1f} % coloured, {100 - cov * 100:.1f} % grey (190)")


if __name__ == "__main__":
    main()
