"""io: raw rig sessions and clips (see docs/interfaces.md).

Raw session D:\\LidarData\\<session> (formats from posewalk_toolkit/rig: session_to_bag_fast.py, laptop/rig_clock.py):
  points.bin    Livox packets: 24-byte header (lidar_ts u8 ns, host_ns u8, time_interval u2 [0.1 us per packet],
                dot_num u2, data_type u1, time_type u1, pad u2) + 96 points (x, y, z i4 mm, refl u1, tag u1).
                Point i of a packet is at lidar_ts + i * time_interval * 100 / 96 ns. (0, 0, 0) = no return.
  imu.bin       lidar_ts u8 ns, host_ns u8, gyro f4 x3 (rad/s), acc f4 x3 (g), 200 Hz, axes = lidar axes
  cam<k>/frames.csv  frame, sensor_ts_ns (Pi CLOCK_MONOTONIC), host_ns, exposure_us, gain, host_rt_ns; <frame:06d>.jpg
  lidar_log.txt "start"/"clock" lines with realtime_ns / monotonic_ns pairs (every 5 s)
Clock: PTP sessions (lidar_ts within 1 h of the logger's realtime) have lidar = Pi realtime; camera mono -> realtime
by a linear fit of the pairs. Older sessions: offset from the lower envelope of packet arrival.
Camera time = mono_to_lidar(sensor_ts) + Kalibr timeshift_cam_imu (what the C++ bags used).
"""
import json
import os
import re
from pathlib import Path

import numpy as np

G = 9.80665
HDR = np.dtype([('lidar_ts', '<u8'), ('host_ns', '<u8'), ('time_interval', '<u2'), ('dot_num', '<u2'),
                ('data_type', 'u1'), ('time_type', 'u1'), ('pad', '<u2')])
PT = np.dtype([('x', '<i4'), ('y', '<i4'), ('z', '<i4'), ('refl', 'u1'), ('tag', 'u1')])
REC = HDR.itemsize + 96 * PT.itemsize
IMU = np.dtype([('lidar_ts', '<u8'), ('host_ns', '<u8'), ('g', '<f4', 3), ('a', '<f4', 3)])
T_MID_OFFSET = 0.0105                                    # s, sensor_ts -> end of exposure (camprep tmid_check, laptop:64)
SCAN_NS = 100_000_000                                    # 100 ms scans, binned from the session's first packet
CALIB_DIR = Path(os.environ.get('RIGSOLVE_CALIB_DIR', r'D:\Repos\PSViewer\posewalk_toolkit\rig\calib\results'))  # Kalibr camchains
T_IL = np.array([-0.011, -0.02329, 0.04412])             # lidar origin in the IMU frame, axes aligned (Mid-360 manual)


def _kalibr(path):
    """The few fields we need from a Kalibr *-imu-camchain.yaml (flat format, no yaml dependency)."""
    txt = Path(path).read_text()
    nums = lambda s: [float(v) for v in re.findall(r'[-+0-9.eE]+', s)]
    T = np.array([nums(r) for r in re.findall(r'^\s*- \[([^\]]*)\]', txt, re.M)[:4]])
    f = lambda k: re.search(rf'^\s*{k}:\s*(.*)$', txt, re.M).group(1)
    return dict(T_C_I=T, K=nums(f('intrinsics')), dist=nums(f('distortion_coeffs')), res=[int(v) for v in nums(f('resolution'))],
                model=f('distortion_model').strip(), shift=float(f('timeshift_cam_imu')))


R_I_L_DEG = (-0.46, -0.24, 0.02)  # motion fit (imucal, 5 cal sessions), A/B decision 2026-10-25 (interfaces.md); same as rig_lio.yaml
# Camera extrinsic correction on top of Kalibr, body (IMU) frame: R_C_I' = R_C_I Exp(rad(r)), t unchanged. With the motion-fit
# R_I_L the cameras keep the LiDAR<->camera agreement (camprep edge fits, office2 control, 2026-10-25; interfaces.md).
CAM_ROT_DEG = {'cam0': (-0.14, -0.26, -0.15), 'cam1': (-0.14, -0.26, 0.40)}


def R_I_L(deg=None):
    """LiDAR -> IMU rotation R = Exp(rad(deg)) about IMU x/y/z, P_I = R P_L + t_I_L. Default R_I_L_DEG; 'nominal' =
    identity (Mid-360 manual "axes aligned": C++ parity only). Override: deg = (rx, ry, rz) or 'nominal', or env
    RIGSOLVE_T_IL_ROT_DEG="rx,ry,rz" / "nominal"."""
    if deg is None:
        env = os.environ.get('RIGSOLVE_T_IL_ROT_DEG')
        deg = (env.strip() if env.strip() == 'nominal' else [float(v) for v in env.split(',')]) if env else R_I_L_DEG
    if isinstance(deg, str):
        if deg != 'nominal':
            raise ValueError(f'R_I_L: {deg!r}')
        return np.eye(3)
    w = np.radians(np.asarray(deg, float)); th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _exp_deg(r):
    w = np.radians(np.asarray(r, float)); th = np.linalg.norm(w)
    if th < 1e-15:
        return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def calib(cams=(0, 1), calib_dir=CALIB_DIR, R_I_L_deg=None, cam_rot='default'):
    """calib.json content: T_I_L and per camera model, size, K (3x3), dist, T_C_I, timeshift.
    R_I_L_deg: LiDAR->IMU rotation (see R_I_L): None = default R_I_L_DEG, 'nominal' = identity, or (rx, ry, rz).
    cam_rot: camera extrinsic correction R_C_I' = R_C_I Exp(r): 'default' = CAM_ROT_DEG, 'kalibr' = plain Kalibr,
    or a dict {'cam0': (rx, ry, rz), ...} in degrees about IMU x/y/z."""
    T_I_L = np.eye(4); T_I_L[:3, 3] = T_IL; T_I_L[:3, :3] = R_I_L(R_I_L_deg)
    rot = ('nominal (identity)' if np.allclose(T_I_L[:3, :3], np.eye(3)) else
           f'default R_I_L_DEG {R_I_L_DEG}' if np.allclose(T_I_L[:3, :3], R_I_L(R_I_L_DEG)) else 'override')
    out = dict(T_I_L=T_I_L.tolist(), source=str(calib_dir), cameras={}, T_I_L_rotation=rot)
    for k in cams:
        c = _kalibr(Path(calib_dir) / f'cam{k}-imu-camchain.yaml')
        fx, fy, cx, cy = c['K']
        T = np.array(c['T_C_I'], float)
        r = (None if cam_rot == 'kalibr' else (CAM_ROT_DEG if cam_rot == 'default' else cam_rot).get(f'cam{k}'))
        if r is not None:
            T[:3, :3] = T[:3, :3] @ _exp_deg(r)
        out['cameras'][f'cam{k}'] = dict(model=c['model'], width=c['res'][0], height=c['res'][1],
                                         K=[[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dist=c['dist'], T_C_I=T.tolist(),
                                         timeshift_cam_imu=c['shift'],
                                         T_C_I_correction_deg=None if r is None else [float(v) for v in r])
    return out


class Session:
    def __init__(self, path):
        self.path = S = Path(path)
        rt, mono = [], []
        for line in (S / 'lidar_log.txt').read_text().splitlines():
            w = line.split()
            if w and w[0] in ('start', 'clock') and 'realtime_ns' in w and 'monotonic_ns' in w:
                rt.append(int(w[w.index('realtime_ns') + 1])); mono.append(int(w[w.index('monotonic_ns') + 1]))
        self.realtime_ns = rt[0]
        self.rt, self.mono = np.array(rt, np.float64), np.array(mono, np.float64)
        self.rt0 = self.rt[0]
        self.a, self.b = np.polyfit(self.rt - self.rt0, self.mono, 1) if len(rt) >= 2 else (1.0, self.mono[0])
        self._buf = np.memmap(S / 'points.bin', np.uint8, 'r')
        n = len(self._buf) // REC
        self._raw = np.frombuffer(self._buf[:n * REC], np.uint8).reshape(n, REC)
        self.hdr = self._raw[:, :HDR.itemsize].copy().view(HDR).ravel()
        self.first_ns = int(self.hdr['lidar_ts'][0])
        self.ptp = abs(float(self.first_ns) - self.rt0) < 3600e9
        if not self.ptp:
            self.off = np.percentile(self.hdr['host_ns'].astype(np.float64) - self.hdr['lidar_ts'].astype(np.float64), 1.0)

    def mono_to_lidar(self, t):
        """Pi CLOCK_MONOTONIC ns -> lidar clock ns."""
        t = np.asarray(t, np.float64)
        return (t - self.b) / self.a + self.rt0 if self.ptp else t - self.off

    @property
    def t_start(self):
        """First lidar packet, s on the lidar clock: session time 0 of the old scripts' --window."""
        return self.first_ns / 1e9

    def imu(self, t0=-np.inf, t1=np.inf):
        """t (N,) s, gyro (N,3) rad/s, acc (N,3) m/s^2, sorted, duplicate stamps dropped."""
        d = np.fromfile(self.path / 'imu.bin', IMU)
        t = d['lidar_ts'].astype(np.float64) / 1e9
        k = (t >= t0) & (t <= t1); d, t = d[k], t[k]
        o = np.argsort(t, kind='stable'); d, t = d[o], t[o]
        keep = np.r_[True, np.diff(t) > 0]
        return t[keep], d['g'][keep].astype(np.float64), d['a'][keep].astype(np.float64) * G

    def lidar(self, t0=-np.inf, t1=np.inf):
        """Points of the 100 ms scans that start in [t0, t1]: t (s, f8), xyz (f4, m, lidar frame), intensity (f4),
        tag (u1), scan_start (index), scan_t (s: the scan's first point, the C++ bag's header stamp)."""
        ts = self.hdr['lidar_ts'].astype(np.int64)
        fid = (ts - self.first_ns) // SCAN_NS
        lo = np.searchsorted(ts, int(t0 * 1e9) - SCAN_NS) if np.isfinite(t0) else 0
        hi = np.searchsorted(ts, int(t1 * 1e9) + SCAN_NS, 'right') if np.isfinite(t1) else len(ts)
        pk = self._raw[lo:hi, HDR.itemsize:].copy().view(PT).reshape(hi - lo, 96)
        step = self.hdr['time_interval'][lo:hi].astype(np.float64) * 100 / 96
        tpt = ts[lo:hi, None] + (step[:, None] * np.arange(96)[None, :]).astype(np.int64)
        f = np.broadcast_to(fid[lo:hi, None], tpt.shape)
        keep = (pk['x'] != 0) | (pk['y'] != 0) | (pk['z'] != 0)
        pk, tpt, f = pk[keep], tpt[keep], f[keep]
        o = np.lexsort((tpt, f)); pk, tpt, f = pk[o], tpt[o], f[o]
        start = np.r_[0, np.flatnonzero(np.diff(f)) + 1]
        ends = np.r_[start[1:], len(f)]
        st = tpt[start] / 1e9
        ks = (st >= t0) & (st <= t1)
        a, b = start[ks][0], ends[ks][-1]                    # scans are contiguous after sorting
        lens = (ends - start)[ks]
        xyz = np.stack([pk['x'][a:b], pk['y'][a:b], pk['z'][a:b]], 1).astype(np.float32) / 1000
        return dict(t=tpt[a:b] / 1e9, xyz=xyz, intensity=pk['refl'][a:b].astype(np.float32), tag=pk['tag'][a:b].copy(),
                    scan_start=np.r_[0, np.cumsum(lens)[:-1]].astype(np.int64), scan_t=st[ks])

    def frames(self, cam, shift=None):
        """Camera frames: structured array idx, t (s, lidar clock + Kalibr timeshift, as the C++ bags), t_mid
        (mid-exposure: SensorTimestamp is end of exposure, so ts + T_MID_OFFSET - exposure/2; camprep, measured on
        cam1 CabotYards_2, +-1 ms; cam0 assumed the same), exposure_us, gain, file."""
        r = np.atleast_1d(np.genfromtxt(self.path / f'cam{cam}' / 'frames.csv', delimiter=',', names=True, dtype=None, encoding=None))
        if shift is None:
            shift = _kalibr(CALIB_DIR / f'cam{cam}-imu-camchain.yaml')['shift']
        out = np.zeros(len(r), [('idx', 'i8'), ('t', 'f8'), ('t_mid', 'f8'), ('exposure_us', 'f8'), ('gain', 'f8'), ('file', 'U16')])
        out['idx'], out['exposure_us'], out['gain'] = r['frame'], r['exposure_us'], r['gain']
        ts = self.mono_to_lidar(r['sensor_ts_ns'].astype(np.float64)) / 1e9
        out['t'] = ts + shift
        out['t_mid'] = ts + T_MID_OFFSET - out['exposure_us'] / 2e6
        out['file'] = [f'{int(i):06d}.jpg' for i in r['frame']]
        return out


def read_tum(path):
    """(t, p (N,3), q (N,4) xyzw) from a TUM file."""
    T = np.loadtxt(path, ndmin=2)
    return T[:, 0], T[:, 1:4], T[:, 4:8]


def write_tum(path, t, p, q):
    np.savetxt(path, np.column_stack([t, p, q]), fmt=['%.6f'] + ['%.6f'] * 3 + ['%.9f'] * 4)


def read_frames_csv(path):
    """Clip cam<k>/frames.csv -> structured array with every column of the header: idx, t, exposure_us, gain, file,
    plus any extras (raw sessions: t_mid, digital_gain, black_level, ...). 'file' and other non-numeric columns are
    strings, idx / seq / frame int64, the rest float64. (Plain parse: np.genfromtxt renames 'file' to 'file_'.)"""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    names = [n.strip() for n in lines[0].split(',')]
    rows = [[v.strip() for v in ln.split(',')] for ln in lines[1:]]

    def kind(j):
        if names[j] in ('idx', 'seq', 'frame'):
            return 'i8'
        try:
            [float(r[j]) for r in rows]
            return 'f8'
        except ValueError:
            return f'U{max([len(r[j]) for r in rows] + [1])}'
    dt = [(n, kind(j)) for j, n in enumerate(names)]
    out = np.zeros(len(rows), dt)
    for j, (n, k) in enumerate(dt):
        out[n] = [int(r[j]) if k == 'i8' else float(r[j]) if k == 'f8' else r[j] for r in rows]
    return out


class Clip:
    """A clip folder: meta (clip.json), calib, imu, lidar, frames[cam], ref[run] = (t, p, q)."""

    def __init__(self, path):
        self.path = P = Path(path)
        self.meta = json.loads((P / 'clip.json').read_text())
        self.calib = json.loads((P / 'calib.json').read_text())
        self.t0, self.t1 = self.meta['t0'], self.meta['t1']
        self.start_state = self.meta.get('start_state')
        self.imu = dict(np.load(P / 'imu.npz'))
        self.lidar = dict(np.load(P / 'lidar.npz'))
        self.frames = {c: read_frames_csv(P / c / 'frames.csv') for c in self.meta.get('cameras', []) if (P / c / 'frames.csv').exists()}
        self.ref = {f.stem: read_tum(f) for f in sorted((P / 'ref').glob('*.tum'))}

    def scans(self):
        """Iterate (scan_t, t, xyz, intensity) per scan."""
        L = self.lidar; s = np.r_[L['scan_start'], len(L['t'])]
        for k in range(len(L['scan_t'])):
            a, b = s[k], s[k + 1]
            yield L['scan_t'][k], L['t'][a:b], L['xyz'][a:b], L['intensity'][a:b]

    def image(self, cam, k):
        return self.path / cam / str(self.frames[cam]['file'][k])

    def raw(self, cam):
        """(n, H, W) uint16 memmap of <cam>/raw.u16 (camprep_plan.md §6: fixed-size right-aligned 10-bit records,
        H x W from raw.json, else calib), or None for JPEG clips."""
        f = self.path / cam / 'raw.u16'
        if not f.exists():
            return None
        js = self.path / cam / 'raw.json'
        if js.exists():
            H, W = json.loads(js.read_text())['shape'][-2:]
        else:
            c = self.calib['cameras'][cam]; H, W = c['height'], c['width']
        return np.memmap(f, np.uint16, 'r').reshape(-1, H, W)


def load_clip(path):
    return Clip(path)


try:
    from .cpp_import import from_cpp_run  # noqa: F401,E402  (back end lane)
except ImportError:
    pass
