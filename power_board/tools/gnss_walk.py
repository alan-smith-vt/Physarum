"""Walk test: log raw GNSS UART + 5 s summaries + PPS count. Runs detached.
usage: python3 gnss_walk.py <outdir> <minutes> <pps_sysfs_dir>
"""
import os, sys, time, glob

out, minutes, ppsdir = sys.argv[1], float(sys.argv[2]), sys.argv[3]
os.makedirs(out, exist_ok=True)
os.system("stty -F /dev/ttyAMA0 115200 raw -echo")   # board UART1 baud (gnss_config.py)
fd = os.open("/dev/ttyAMA0", os.O_RDONLY | os.O_NONBLOCK)
raw = open(f"{out}/raw.ubx", "wb")
log = open(f"{out}/summary.log", "a", buffering=1)


def pps_seq():
    try:
        s = open(f"{ppsdir}/assert").read().strip()  # "1796920000.123#42"
        return int(s.split("#")[1]) if "#" in s else 0
    except OSError:
        return -1


log.write("time fix_q sats hdop lat lon pps_total pps_last5s bytes\n")
end = time.time() + minutes * 60
buf = b""; total = 0; last_print = 0; gga = None; p0 = pps_seq(); plast = p0
while time.time() < end:
    try:
        d = os.read(fd, 65536)
    except BlockingIOError:
        d = b""
    if d:
        raw.write(d); total += len(d); buf = (buf + d)[-8192:]
        for line in buf.split(b"\n"):
            if line.startswith(b"$GNGGA") and line.endswith(b"\r"):
                gga = line.decode(errors="replace").strip()
    now = time.time()
    if now - last_print >= 5:
        f = (gga or "").split(",") + [""] * 15
        p = pps_seq()
        log.write(f"{time.strftime('%H:%M:%S')} {f[6] or '-'} {f[7] or '-'} {f[8] or '-'} "
                  f"{f[2] or '-'}{f[3]} {f[4] or '-'}{f[5]} {p - p0} {p - plast} {total}\n")
        plast = p; last_print = now; raw.flush()
    time.sleep(0.05)
log.write("done\n")
