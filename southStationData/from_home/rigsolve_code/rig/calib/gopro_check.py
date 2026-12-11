"""Visual check of the GoPro <-> lidar calibration on static spots.

    python gopro_check.py <session_dir> [spot ...]       (default: the first two spots in dvlc_in/)

For each spot: renders the dense static scan from the GoPro's calibrated pose as an equirectangular intensity
panorama and writes <session>/check/<spot>_checker.jpg (photo and lidar in alternating tiles: edges should run
straight across tile borders) and <spot>_colored.ply (the scan coloured from the photo, for CloudCompare).
Uses results.T_lidar_camera from <session>/dvlc_data/calib.json (camera -> lidar; equirectangular camera frame:
z image centre, x right, y down).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation as Rot

S = Path(sys.argv[1])
T = json.loads((S / 'dvlc_data' / 'calib.json').read_text())['results']['T_lidar_camera']
t_lc, R_lc = np.array(T[:3]), Rot.from_quat(T[3:]).as_matrix()
spots = sys.argv[2:] or [d.name for d in sorted((S / 'dvlc_in').iterdir()) if (d / 'cloud.ply').exists()][:2]
out = S / 'check'
out.mkdir(exist_ok=True)
W, H, TILE = 1920, 960, 120


def load_ply(p):
    raw = p.read_bytes()
    k = raw.find(b'end_header\n') + len('end_header\n')
    return np.frombuffer(raw[k:], dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4')])


def project(pc, w, h):
    b = pc / np.linalg.norm(pc, axis=1, keepdims=True)
    lon = np.arctan2(b[:, 0], b[:, 2]); lat = -np.arcsin(np.clip(b[:, 1], -1, 1))
    return (np.clip(((0.5 + lon / (2 * np.pi)) * w).astype(int), 0, w - 1),
            np.clip(((0.5 - lat / np.pi) * h).astype(int), 0, h - 1))


for sp in spots:
    v = load_ply(S / 'dvlc_in' / sp / 'cloud.ply')
    pl = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    r = np.linalg.norm(pl, axis=1)
    keep = (r > 0.5) & (r < 30)
    pl, inten = pl[keep], v['i'][keep]
    pc = (pl - t_lc) @ R_lc                       # lidar -> camera: R_lc^T (p - t)
    photo = Image.open(S / 'dvlc_in' / sp / 'image.jpg').convert('RGB')
    ph = np.asarray(photo.resize((W, H), Image.LANCZOS), np.float64)
    u, vv = project(pc, W, H)
    # lidar panorama: nearest return per pixel (z-buffer), intensity rank-equalized
    depth = np.linalg.norm(pc, axis=1)
    order = np.argsort(-depth)                     # far first, near overwrites
    rank = np.argsort(np.argsort(inten)) / len(inten)
    pano = np.full((H, W), np.nan)
    pano[vv[order], u[order]] = rank[order]
    m = ~np.isnan(pano)
    w = gaussian_filter(m.astype(float), 1.5)
    fill = np.where(w > 0.2, gaussian_filter(np.nan_to_num(pano), 1.5) / np.maximum(w, 1e-6), np.nan)
    gray = ph.mean(2)
    lid = np.nan_to_num(fill, nan=0.0) * 255
    yy, xx = np.mgrid[0:H, 0:W]
    tiles = ((yy // TILE + xx // TILE) % 2 == 0) & (w > 0.2)
    chk = np.where(tiles, lid, gray)
    Image.fromarray(chk.clip(0, 255).astype(np.uint8)).save(out / f'{sp}_checker.jpg', quality=92)
    # coloured cloud: each point takes the photo colour at its projection (full-res photo)
    full = np.asarray(photo, np.uint8)
    uf, vf = project(pc, full.shape[1], full.shape[0])
    sub = np.random.default_rng(0).choice(len(pl), min(len(pl), 2_000_000), replace=False)
    col = full[vf[sub], uf[sub]]
    rec = np.zeros(len(sub), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    rec['x'], rec['y'], rec['z'] = pl[sub, 0], pl[sub, 1], pl[sub, 2]
    rec['r'], rec['g'], rec['b'] = col[:, 0], col[:, 1], col[:, 2]
    with open(out / f'{sp}_colored.ply', 'wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\nproperty float x\nproperty float y\n'
                 'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        f.write(rec.tobytes())
    print(f'{sp}: {m.mean():.0%} of the panorama covered -> {out / (sp + "_checker.jpg")}, {sp}_colored.ply')
