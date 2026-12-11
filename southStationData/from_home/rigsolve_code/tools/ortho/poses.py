"""GoPro photo poses on the joint trajectory (traj_solved_seg.tum) -> photos.npz.
Rigid pose T_W_C = T_W_I(t) T_I_L T_L_C; levelled (what the image shows) = colouriser model: heading kept, vertical
from gravity, pitch from XMP PosePitchDegrees (checker-ties2 gopro_unlevel xmp model). Camera frame: z fwd, y down,
equirect lon = atan2(x, z), lat = -asin(y)."""
import csv, glob, json, os, re, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

ST = Path(r'C:/LidarData/2026-11-17_southstation')
REPO = Path(__file__).resolve().parents[2]
TAGS = [ST / 'tags_s12'] + [Path(rf'C:/Users/Alan/TetherWork/checker-ties2/work/{s}_lio/tags') for s in ('t7', 't8', 't9', 't11')]


def T_I_C():
    cal = json.loads((REPO / 'rig/calib/results/gopro-lidar-calib.json').read_text())['results']['T_lidar_camera']
    TLC = np.eye(4); TLC[:3, :3] = Rot.from_quat(cal[3:7]).as_matrix(); TLC[:3, 3] = cal[:3]
    rd = json.loads((REPO / 'rig/calib/results/2026-11-13/lidar_imu.json').read_text())['rotation_deg']
    sys.path.insert(0, str(REPO / 'src')); from rigsolve import io
    TIL = np.eye(4); TIL[:3, :3] = io.R_I_L(rd); TIL[:3, 3] = io.T_IL
    return TIL @ TLC


def xmp_pitch(path):
    xm = Path(path).read_bytes()[:400000]; xm = xm[xm.find(b'<x:xmpmeta'):xm.find(b'</x:xmpmeta>')].decode('utf8', 'ignore')
    m = re.search(r'PosePitchDegrees[=>"]+([-0-9.]+)', xm); return float(m.group(1)) if m else np.nan


def level(R, pitch):
    up = np.array([0, 0, 1.0]); f = R[:, 2] - (R[:, 2] @ up) * up; f /= np.linalg.norm(f); y = -up
    a = np.radians(pitch); Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return np.c_[np.cross(y, f), y, f] @ Rx


def main(out):
    paths = {}
    for p in glob.glob(str(ST / '*/gopro/*.JPG')) + glob.glob(str(ST / 'gopro_card*/DCIM/*/*.JPG')):
        paths.setdefault(os.path.basename(p), p)
    T = np.loadtxt(ST / 'runs/joint_pass1g_ba/traj_solved_seg.tum'); T = T[np.unique(T[:, 0], return_index=True)[1]]
    sl = Slerp(T[:, 0], Rot.from_quat(T[:, 4:8])); TIC = T_I_C()
    rows = []
    for d in TAGS:
        sp = {r['file']: r for r in csv.DictReader(open(d / 'photo_times_all.csv'))}
        for r in csv.DictReader(open(d / 'photo_poses_full.csv')):
            t = float(r['lidar_s'])
            if r['file'] not in paths or not (T[0, 0] <= t <= T[-1, 0]): continue
            gap = np.min(np.abs(T[:, 0] - t))
            if gap > 0.2: continue                       # in a trajectory gap between scans
            rows.append((r['file'], t, float(r.get('speed_mps') or 'nan'), int(sp.get(r['file'], {}).get('keep', 1) or 1)))
    rows.sort(key=lambda r: r[1])
    t = np.array([r[1] for r in rows])
    Rw = sl(t).as_matrix(); pw = np.stack([np.interp(t, T[:, 0], T[:, c]) for c in (1, 2, 3)], 1)
    Rr = Rw @ TIC[:3, :3]; C = pw + Rw @ TIC[:3, 3]
    pitch = np.array([xmp_pitch(paths[r[0]]) for r in rows])
    Rl = np.stack([level(Rr[i], 0 if np.isnan(pitch[i]) else pitch[i]) for i in range(len(rows))])
    np.savez(out, path=np.array([paths[r[0]] for r in rows]), t=t, speed=np.array([r[2] for r in rows]),
             keep=np.array([r[3] for r in rows]), C=C, R_rigid=Rr, R=Rl, pitch=pitch)
    print(len(rows), 'photos posed; pitch nan:', int(np.isnan(pitch).sum()))


if __name__ == '__main__':
    main(sys.argv[1])
