"""Undo the GoPro's horizon levelling in tags.csv: positions back into the rigid-mount camera frame.

    python tools/gopro_unlevel.py RUN_DIR TAGS_DIR OUT_DIR [--max-speed S] [--max-dist D]

The GoPro (horizon levelling on, 17 Nov) rolls each stitched photo about its optical axis (sphere -z) so the image
x axis is horizontal. rigsolve.tags.load_ties assumes a rigid mount (T_lidar_camera), so a photo taken with the rig
rolled (side rests: ~90 deg) puts the tag 90 deg away (the "phantom" sightings). Here, per photo, the rigid camera
pose comes from the run (traj.tum at the photo time, through T_I_L and gopro-lidar-calib.json), the levelled frame
is that pose rolled about its optical axis until x is horizontal, and each sighting (x, y, z, normal) is rotated
from the levelled frame into the rigid frame. Measured on s12_lio vs lidar-identified tags: median error 0.190 ->
0.152 m with --model xmp (0.143 roll-only; p90 0.69 -> 0.44, 197 sightings); side rests 5.04 -> 0.31 m (20). Default xmp
(the colouriser model, rigsolve-colour colourise.py level + pose_pitch). Levelling pitch to gravity without the XMP pitch
well made upright sightings worse (median 1.35 m).
Optional filters: --max-speed (m/s, photo_times_all.csv) and --max-dist (m). Writes OUT_DIR/tags.csv plus copies of
photo_poses_full.csv, photo_times_all.csv, gopro-lidar-calib.json (an ordinary --tags folder).
"""
import argparse, csv, json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import checker_visits as cv
from rigsolve import so3
from rigsolve.cpp_import import read_tum


def xmp_pitch(path):
    """XMP PosePitchDegrees the GoPro writes from its IMU (as rigsolve-colour colourise.pose_pitch)."""
    import re
    xm = Path(path).read_bytes()[:400000]; xm = xm[xm.find(b'<x:xmpmeta'):xm.find(b'</x:xmpmeta>')].decode('utf8', 'ignore')
    m = re.search(r'PosePitchDegrees[=>"]+([-0-9.]+)', xm); return float(m.group(1)) if m else None


def xmp_level(R, pitch_deg):
    """colourise.level + pose_pitch: heading kept, vertical from gravity, then rotated about x by the XMP pitch."""
    up = np.array([0, 0, 1.0]); f = R[:, 2] - (R[:, 2] @ up) * up; f /= np.linalg.norm(f); y = -up
    a = np.radians(pitch_deg); Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return np.c_[np.cross(y, f), y, f] @ Rx


def roll_level(R):
    z = R[:, 2]; x = np.cross([0, 0, -1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    return np.c_[x, y, z]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run'); ap.add_argument('tags'); ap.add_argument('out')
    ap.add_argument('--model', choices=['xmp', 'roll'], default='xmp', help='xmp: colouriser model (gravity + XMP pitch); roll: roll-only')
    ap.add_argument('--photos', default='', help="';'-separated folders with the JPGs (xmp model)")
    ap.add_argument('--max-speed', type=float, default=None); ap.add_argument('--max-dist', type=float, default=None)
    a = ap.parse_args()
    td, out = Path(a.tags), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, T = read_tum(Path(a.run) / 'traj.tum')
    cal = json.loads((td / 'gopro-lidar-calib.json').read_text())['results']['T_lidar_camera']
    TLC = np.eye(4); TLC[:3, :3] = so3.quat_to_R(np.array(cal[3:7])); TLC[:3, 3] = cal[:3]
    TIC = cv.T_I_L() @ TLC
    pt = {r['file']: float(r['lidar_s']) for r in csv.DictReader(open(td / 'photo_poses_full.csv'))}
    sp = {r['file']: float(r['speed_mps']) for r in csv.DictReader(open(td / 'photo_times_all.csv'))}
    S = np.diag([1.0, -1.0, -1.0])                       # sphere (x right, y up, -z fwd) <-> camera (x right, y down, z fwd)
    rows = list(csv.DictReader(open(td / 'tags.csv'))); keep = []; n_out = 0; big = 0
    for r in rows:
        f = r['file']
        if f not in pt or not (t[0] <= pt[f] <= t[-1]):
            n_out += 1; continue
        if a.max_speed is not None and sp.get(f, 9) > a.max_speed: continue
        if a.max_dist is not None and float(r['dist']) >= a.max_dist: continue
        R = (cv.pose_at(t, T, pt[f]) @ TIC)[:3, :3]
        if a.model == 'xmp':
            ph = next((Path(d) / f for d in a.photos.split(';') if (Path(d) / f).exists()), None)
            pit = xmp_pitch(ph) if ph else None
            if pit is None:
                n_out += 1; continue
            L = xmp_level(R, pit)
        else:
            L = roll_level(R)
        M = S @ R.T @ L @ S                  # levelled sphere -> rigid sphere
        if np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))) > 30: big += 1
        for k in (('x', 'y', 'z'), ('nx', 'ny', 'nz')):
            v = M @ np.array([float(r[c]) for c in k])
            for c, val in zip(k, v): r[c] = f'{val:.4f}'
        keep.append(r)
    w = csv.DictWriter(open(out / 'tags.csv', 'w', newline=''), list(rows[0])); w.writeheader(); w.writerows(keep)
    for fn in ('photo_poses_full.csv', 'photo_times_all.csv', 'gopro-lidar-calib.json'):
        shutil.copy(td / fn, out / fn)
    print(f'{len(rows)} sightings -> {len(keep)} written ({big} rotated by > 30 deg, {n_out} outside the run) -> {out}')


if __name__ == '__main__':
    main()
