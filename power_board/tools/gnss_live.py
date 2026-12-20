"""Live GNSS status for the phone: runs on the Pi, reads the ZED-F9P's UART copy and serves one JSON snapshot.

usage (on the Pi):  python3 gnss_live.py [port] [log_dir]
    GET http://<pi>:<port>/status  -> JSON (below), updated as NMEA arrives (1 Hz)
    GET http://<pi>:<port>/        -> the same JSON (handy in a browser)
Started detached:   setsid nohup python3 ~/gnss_live.py 8771 ~/gnss_test > ~/gnss_live.out 2>&1 &

Needs the UART0 and PPS overlays (today they are loaded at runtime and gone after a reboot: GNSS_TESTS.md);
this script loads them with `sudo -n dtoverlay` if /dev/ttyAMA0 or the pps-gpio device is missing.
With log_dir, the raw stream (UBX + NMEA) is also appended to <log_dir>/live_<time>.ubx, so a walk is recorded
whether or not the phone is watching.

JSON: {"t": unix time, "age": s since the last byte, "bytes": n, "fix": GGA quality (0 none, 1 GPS, 2 DGNSS, ...),
       "mode": GSA 1/2/3 (no fix / 2D / 3D), "used": sats used, "hdop": float, "lat", "lon", "alt",
       "sats": [{"sys": "GP", "sv": 12, "el": 45, "az": 120, "cn0": 41, "used": true}, ...],
       "seen", "ge35", "best", "top4", "pps": pulse count, "pps_rate": pulses in the last 10 s,
       "nmea_ok", "nmea_bad"}
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8771
LOG_DIR = sys.argv[2] if len(sys.argv) > 2 else None
TTY, BAUD = "/dev/ttyAMA0", 115200          # board UART1 baud (gnss_config.py)
SAT_TTL = 5.0                                   # drop a satellite not reported for this long

lock = threading.Lock()
state = dict(t=0.0, age=None, bytes=0, fix=0, mode=1, used=0, hdop=None, lat=None, lon=None, alt=None, sats=[],
             seen=0, ge35=0, best=0, top4=0.0, pps=None, pps_rate=0, nmea_ok=0, nmea_bad=0)
sats = {}                                       # (talker, sv, signal) -> dict(el, az, cn0, t)
used_ids = {}                                   # talker system id -> set of sv numbers (from GSA)
last_byte = 0.0
pps_hist = []                                   # (time, count)


def ensure_overlays():
    if not os.path.exists(TTY):
        subprocess.run(["sudo", "-n", "dtoverlay", "uart0-pi5"], check=False)
    if not any("pps@12" in open(f"{p}/name").read() for p in glob.glob("/sys/class/pps/pps*")):
        subprocess.run(["sudo", "-n", "dtoverlay", "pps-gpio", "gpiopin=18"], check=False)
    time.sleep(1)


def pps_dir():
    for p in glob.glob("/sys/class/pps/pps*"):
        if "pps@12" in open(f"{p}/name").read():            # the pps-gpio device (pps0 is the PHY's ptp0)
            return p
    return None


def nmea_ok(line):
    if "*" not in line:
        return False
    body, ck = line[1:].split("*", 1)
    c = 0
    for ch in body:
        c ^= ord(ch)
    return ck[:2].upper() == f"{c:02X}"


def handle(line):
    global sats
    f = line.split("*")[0].split(",")
    talker, kind = f[0][1:3], f[0][3:6]
    now = time.time()
    with lock:
        if kind == "GGA" and len(f) > 9:
            state["fix"] = int(f[6] or 0)
            state["used"] = int(f[7] or 0)
            state["hdop"] = float(f[8]) if f[8] else None
            state["alt"] = float(f[9]) if f[9] else None
            if f[2] and f[4]:
                lat = int(f[2][:2]) + float(f[2][2:]) / 60
                lon = int(f[4][:3]) + float(f[4][3:]) / 60
                state["lat"] = -lat if f[3] == "S" else lat
                state["lon"] = -lon if f[5] == "W" else lon
            else:
                state["lat"] = state["lon"] = None
            summarize(now)
        elif kind == "GSA" and len(f) > 17:
            state["mode"] = int(f[2] or 1)
            sysid = f[18] if len(f) > 18 else "?"              # NMEA 4.11 system id
            used_ids[sysid] = {int(s) for s in f[3:15] if s}
        elif kind == "GSV" and len(f) > 4:
            sig = f[-1] if (len(f) - 4) % 4 == 1 else "1"      # NMEA 4.11: trailing signal id (L1, L2, ...)
            for k in range(4, len(f) - 3, 4):
                sv, el, az, cn = f[k:k + 4]
                if sv:
                    sats[(talker, int(sv), sig)] = dict(el=int(el) if el else None, az=int(az) if az else None,
                                                        cn0=int(cn) if cn else 0, t=now)


SYSID = {"GP": "1", "GL": "2", "GA": "3", "GB": "4", "GQ": "5"}


def summarize(now):
    for k in [k for k, v in sats.items() if now - v["t"] > SAT_TTL]:
        del sats[k]
    best = {}                                                  # strongest signal per satellite
    for (talker, sv, _sig), v in sats.items():
        b = best.get((talker, sv))
        if b is None or v["cn0"] > b["cn0"] or (b["el"] is None and v["el"] is not None):
            best[(talker, sv)] = v
    out = []
    for (talker, sv), v in sorted(best.items()):
        out.append(dict(sys=talker, sv=sv, el=v["el"], az=v["az"], cn0=v["cn0"],
                        used=sv in used_ids.get(SYSID.get(talker, "?"), set())))
    cn = sorted((s["cn0"] for s in out if s["cn0"] > 0), reverse=True)
    state.update(t=now, sats=out, seen=len(cn), ge35=sum(c >= 35 for c in cn), best=cn[0] if cn else 0,
                 top4=round(sum(cn[:4]) / len(cn[:4]), 1) if cn else 0.0)


def reader():
    global last_byte
    os.system(f"stty -F {TTY} {BAUD} raw -echo")
    raw = None
    if LOG_DIR:
        os.makedirs(LOG_DIR, exist_ok=True)
        raw = open(os.path.join(LOG_DIR, time.strftime("live_%Y%m%d_%H%M%S.ubx")), "ab", buffering=0)   # survive a power cut
    fd = os.open(TTY, os.O_RDONLY)
    buf = b""
    while True:
        d = os.read(fd, 4096)
        if not d:
            continue
        last_byte = time.time()
        if raw:
            raw.write(d)
        with lock:
            state["bytes"] += len(d)
        buf += d
        # Frame the mixed stream properly: skip UBX frames by their length (their binary payloads can hold '$',
        # '*' and newline bytes, which a split-on-newline parser miscounted as bad NMEA, 2026-12-20).
        i = 0
        while i < len(buf):
            if buf[i] == 0xB5 and i + 1 == len(buf):          # sync split across reads: wait for the rest
                break
            if buf[i:i + 2] == b"\xb5\x62":
                if i + 6 > len(buf):
                    break
                n = int.from_bytes(buf[i + 4:i + 6], "little")
                if i + 8 + n > len(buf):
                    break
                i += 8 + n
                continue
            if buf[i:i + 1] == b"$":
                j = buf.find(b"\n", i)
                if j < 0:
                    break
                s = buf[i:j].decode("ascii", "replace").strip()
                ok = nmea_ok(s)
                with lock:
                    state["nmea_ok" if ok else "nmea_bad"] += 1
                if ok:
                    try:
                        handle(s)
                    except (ValueError, IndexError):
                        pass
                i = j + 1
                continue
            i += 1                                             # stray byte: resync
        buf = buf[i:]
        if len(buf) > 65536:
            buf = buf[-4096:]


def pps_reader():
    while True:
        p = pps_dir()
        try:
            n = int(open(f"{p}/assert").read().strip().split("#")[1]) if p else None
        except (OSError, IndexError, ValueError):
            n = None
        now = time.time()
        with lock:
            state["pps"] = n
            if n is not None:
                pps_hist.append((now, n))
                while pps_hist and now - pps_hist[0][0] > 10:
                    pps_hist.pop(0)
                state["pps_rate"] = pps_hist[-1][1] - pps_hist[0][1] if len(pps_hist) > 1 else 0
        time.sleep(1)


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            s = dict(state)
            s["age"] = round(time.time() - last_byte, 1) if last_byte else None
        body = json.dumps(s).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ensure_overlays()
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=pps_reader, daemon=True).start()
    print(f"gnss_live on :{PORT}, log {LOG_DIR}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
