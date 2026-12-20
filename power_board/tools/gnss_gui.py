"""Live GNSS signal page, two sources side by side: the ZED-F9P over USB, and its UART1 copy on the Pi.
usage: python gnss_gui.py COM4 <outdir> [ssh_host]     then open http://127.0.0.1:8770
Per source: raw stream -> <outdir>/raw_<src>_<time>.ubx, 1 Hz summary -> <outdir>/summary_<time>.csv
The stream parser splits UBX frames and NMEA lines and checks each one's checksum (link-quality counters).
"""
import json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import serial

COM, OUT = sys.argv[1], sys.argv[2]
HOST = sys.argv[3] if len(sys.argv) > 3 else "lidarpi"
os.makedirs(OUT, exist_ok=True)
stamp = time.strftime("%Y%m%d_%H%M%S")
summ = open(os.path.join(OUT, f"summary_{stamp}.csv"), "a", buffering=1)
summ.write("time,src,stale,fix_q,sats_used,hdop,lat,lon,sats_seen,sats_ge35,best_cn0,mean_top4,ubx_ok,ubx_bad,nmea_ok,nmea_bad,pps\n")

SYS = {"GP": "GPS", "GL": "GLONASS", "GA": "Galileo", "GB": "BeiDou", "GQ": "QZSS", "GN": "multi"}
lock = threading.Lock()
T0 = time.time()


class Source:
    def __init__(self, name):
        self.name = name
        self.raw = open(os.path.join(OUT, f"raw_{name}_{stamp}.ubx"), "wb")
        self.sats, self.gga, self.history = {}, {}, []
        self.bytes = self.ubx_ok = self.ubx_bad = self.nmea_ok = self.nmea_bad = 0
        self.first_fix = None
        self.last_data = 0.0
        self.status = "starting"
        self.pps = None  # pulse count, Pi only
        self.pps_t = 0.0  # when pps was last read
        self.buf = b""

    def feed(self, d):
        self.raw.write(d)
        self.bytes += len(d)
        self.last_data = time.time()
        b = self.buf + d
        i = 0
        while i < len(b):
            if b[i] == 0xB5:
                if len(b) - i < 6:
                    break
                if b[i + 1] != 0x62:
                    i += 1
                    continue
                n = b[i + 4] | (b[i + 5] << 8)
                if n > 8192:  # not a real frame
                    self.ubx_bad += 1
                    i += 1
                    continue
                if len(b) - i < 8 + n:
                    break
                ca = cb = 0
                for c in b[i + 2:i + 6 + n]:
                    ca = (ca + c) & 0xFF
                    cb = (cb + ca) & 0xFF
                if b[i + 6 + n] == ca and b[i + 7 + n] == cb:
                    self.ubx_ok += 1
                    i += 8 + n
                else:
                    self.ubx_bad += 1
                    i += 1
            elif b[i] == 0x24:  # '$'
                j = b.find(b"\n", i)
                if j < 0:
                    if len(b) - i > 200:
                        self.nmea_bad += 1
                        i += 1
                        continue
                    break
                self.nmea(b[i:j].decode("ascii", "replace").strip())
                i = j + 1
            else:
                i += 1
        self.buf = b[i:][-16384:]

    def nmea(self, line):
        if "*" not in line:
            self.nmea_bad += 1
            return
        body, ck = line[1:].split("*", 1)
        x = 0
        for c in body:
            x ^= ord(c)
        if ck[:2].upper() != f"{x:02X}":
            self.nmea_bad += 1
            return
        self.nmea_ok += 1
        f = body.split(",")
        tag, kind = f[0][:2], f[0][2:]
        now = time.time()
        if kind == "GSV":
            sig = f[-1] if (len(f) - 4) % 4 == 1 else ""
            for k in range(4, len(f) - 3, 4):
                prn, el, az, cn = f[k:k + 4]
                if prn and cn:
                    key = f"{tag}{prn}s{sig}"
                    self.sats[key] = {"sys": SYS.get(tag, tag), "prn": prn, "sig": sig, "el": el, "cn0": int(cn), "t": now}
        elif kind == "GGA":
            self.gga = {"q": f[6], "used": f[7], "hdop": f[8], "lat": f"{f[2]}{f[3]}", "lon": f"{f[4]}{f[5]}"}
            if f[6] not in ("", "0") and self.first_fix is None:
                self.first_fix = now - T0

    def snap(self):
        now = time.time()
        stale = now - self.last_data > 3  # no bytes lately: never report old fix / PPS values as current
        sats = sorted((s for s in self.sats.values() if now - s["t"] < 5), key=lambda s: -s["cn0"])
        cns = [s["cn0"] for s in sats]
        return {"name": self.name, "status": f"NO DATA for {now - self.last_data:.0f}s" if stale else "live",
                "stale": stale, "sats": sats, "gga": {} if stale else self.gga, "seen": len(sats), "ge35": sum(c >= 35 for c in cns),
                "best": cns[0] if cns else 0, "top4": round(sum(cns[:4]) / len(cns[:4]), 1) if cns else 0,
                "bytes": self.bytes, "ubx_ok": self.ubx_ok, "ubx_bad": self.ubx_bad,
                "nmea_ok": self.nmea_ok, "nmea_bad": self.nmea_bad, "first_fix": self.first_fix,
                "pps": self.pps if now - self.pps_t < 3 else None, "history": self.history[-600:]}


usb, pi = Source("usb"), Source("pi")
SOURCES = [usb, pi]


def usb_reader():
    while True:
        try:
            sp = serial.Serial(COM, 460800, timeout=0.5)
            usb.status = "live"
            while True:
                d = sp.read(4096)
                if d:
                    with lock:
                        usb.feed(d)
        except Exception as e:
            usb.status = f"USB error: {e}"
            time.sleep(2)


def ssh_lines(cmd):
    return subprocess.Popen(["ssh", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=5", HOST, cmd],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)


def pi_reader():
    while True:
        pi.status = "connecting ssh"
        p = ssh_lines("stty -F /dev/ttyAMA0 115200 raw -echo && exec cat /dev/ttyAMA0")   # board UART1 baud
        while True:
            d = p.stdout.read1(4096)
            if not d:
                break
            with lock:
                pi.feed(d)
        pi.status = "ssh dropped, retrying"
        time.sleep(3)


def pi_pps():
    while True:
        p = ssh_lines("while sleep 1; do cat /sys/class/pps/pps1/assert 2>/dev/null || echo none; done")
        for line in p.stdout:
            s = line.decode().strip()
            with lock:
                pi.pps = int(s.split("#")[1]) if "#" in s else None
                pi.pps_t = time.time()
        time.sleep(3)


def logger():
    while True:
        time.sleep(1)
        with lock:
            for src in SOURCES:
                s = src.snap()
                g = s["gga"]
                src.history.append([round(time.time() - T0), s["top4"], int(g.get("used") or 0)])
                summ.write(f"{time.strftime('%H:%M:%S')},{src.name},{int(s['stale'])},{g.get('q','')},{g.get('used','')},{g.get('hdop','')},"
                           f"{g.get('lat','')},{g.get('lon','')},{s['seen']},{s['ge35']},{s['best']},{s['top4']},"
                           f"{s['ubx_ok']},{s['ubx_bad']},{s['nmea_ok']},{s['nmea_bad']},{'' if s['pps'] is None else s['pps']}\n")
                src.raw.flush()


PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>GNSS walk</title>
<style>
body{font:14px system-ui,sans-serif;margin:12px;background:#111;color:#eee}
.cols{display:flex;gap:16px;flex-wrap:wrap}.col{flex:1;min-width:420px}
h2{margin:4px 0 8px}.st{font-size:13px;color:#aaa;font-weight:normal}
.big{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
.big div{background:#222;padding:6px 10px;border-radius:8px;min-width:88px;font-size:12px;color:#aaa}
.big b{display:block;font-size:24px;color:#eee}
.fix0{color:#f66!important}.fix1{color:#6d6!important}.warn{color:#fb4!important}
.row{display:flex;align-items:center;gap:6px;margin:1px 0;font-family:monospace;font-size:12px}
.lbl{width:120px}.bar{height:12px;border-radius:3px}
canvas{background:#1a1a1a;border-radius:8px;width:100%;height:120px}
.hint{color:#999;font-size:12px;margin:4px 0}
</style></head><body>
<div class="hint">Green: mean of the 4 strongest signals (dB-Hz, dashed = 35). Blue: satellites used. Open sky should sit at 40-50 with 10+ used.
Link = frames that passed their checksum; bad &gt; 0 on the Pi but not USB means the wires.</div>
<div class="cols" id="cols"></div>
<script>
const FIX={"0":"none","1":"GPS","2":"DGPS","4":"RTK fix","5":"RTK float","6":"DR"};
function col(c){return c>=40?"#4c4":c>=35?"#9c3":c>=28?"#db3":"#d55"}
function card(l,v,cls){return `<div>${l}<b class="${cls||""}">${v}</b></div>`}
function render(s,i){
 const g=s.gga||{},q=g.q||"0";
 let h=`<div class="col"><h2>${s.name==="usb"?"USB (laptop)":"Pi UART"} <span class="st" style="${s.stale?"color:#f66;font-weight:bold":""}">${s.status} · ${(s.bytes/1024).toFixed(0)} KB</span></h2><div class="big">`;
 h+=card("Fix",FIX[q]||q,q==="0"?"fix0":"fix1")+card("Used",g.used||0)+card("Seen",s.seen)+card("&ge;35",s.ge35)+card("Top-4",s.top4)+card("HDOP",g.hdop||"-");
 h+=card("First fix",s.first_fix==null?"-":Math.round(s.first_fix)+"s");
 h+=card("Link UBX ok/bad",`${s.ubx_ok}/${s.ubx_bad}`,s.ubx_bad?"warn":"")+card("NMEA ok/bad",`${s.nmea_ok}/${s.nmea_bad}`,s.nmea_bad?"warn":"");
 if(s.name==="pi")h+=card("PPS pulses",s.pps==null?"-":s.pps);
 h+=`</div><canvas id="c${i}" width="600" height="120"></canvas>`;
 h+=s.sats.map(x=>`<div class="row"><span class="lbl">${x.sys} ${x.prn}${x.sig?" s"+x.sig:""}</span><span class="bar" style="width:${x.cn0*6}px;background:${col(x.cn0)}"></span><span>${x.cn0} el ${x.el||"?"}</span></div>`).join("");
 return h+"</div>";
}
function plot(s,i){const cv=document.getElementById("c"+i),k=cv.getContext("2d"),W=cv.width,H=cv.height,h=s.history;
 const y=v=>H-v/55*H;k.strokeStyle="#555";k.setLineDash([4,4]);k.beginPath();k.moveTo(0,y(35));k.lineTo(W,y(35));k.stroke();k.setLineDash([]);
 if(h.length<2)return;const x=j=>j/(h.length-1)*W;
 k.strokeStyle="#4c4";k.beginPath();h.forEach((p,j)=>j?k.lineTo(x(j),y(p[1])):k.moveTo(x(j),y(p[1])));k.stroke();
 k.strokeStyle="#59f";k.beginPath();h.forEach((p,j)=>j?k.lineTo(x(j),y(p[2]*2)):k.moveTo(x(j),y(p[2]*2)));k.stroke();}
async function tick(){try{const d=await (await fetch("/data")).json();
 document.getElementById("cols").innerHTML=d.map(render).join("");d.forEach(plot);}catch(e){}}
setInterval(tick,1000);tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/data"):
            with lock:
                body = json.dumps([s.snap() for s in SOURCES]).encode()
            ctype = "application/json"
        else:
            body, ctype = PAGE.encode(), "text/html"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


for fn in (usb_reader, pi_reader, pi_pps, logger):
    threading.Thread(target=fn, daemon=True).start()
print(f"serving http://127.0.0.1:8770  logs -> {OUT}", flush=True)
ThreadingHTTPServer(("127.0.0.1", 8770), H).serve_forever()
