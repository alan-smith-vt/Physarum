"""Configure the ZED-F9P (SparkFun GPS-RTK-SMA) for PPK logging, and verify.

Sets, in RAM + BBR + flash (survives power-off):
  - UBX-RXM-RAWX and UBX-RXM-SFRBX output on UART1 and USB, every epoch (1 Hz default rate)
  - UART1 baud 115200 (38400 is too slow for raw data; the 1 Hz stream is ~2.7 kB/s, 23 % of 115200; was 460800
    until 2026-12-20, which also ran clean; raise it again for >= 4 Hz output; the Pi reads UART1)
Then listens and counts RAWX / SFRBX / NAV-PVT frames.

    python gnss_config.py COM3            # configure + verify
    python gnss_config.py COM3 --check    # verify only
"""
import struct
import sys
import time

import serial

KEYS = [  # (key id, size bytes, value)
    (0x209102A5, 1, 1),        # CFG-MSGOUT-UBX_RXM_RAWX_UART1
    (0x209102A7, 1, 1),        # CFG-MSGOUT-UBX_RXM_RAWX_USB
    (0x20910232, 1, 1),        # CFG-MSGOUT-UBX_RXM_SFRBX_UART1
    (0x20910234, 1, 1),        # CFG-MSGOUT-UBX_RXM_SFRBX_USB
    (0x40520001, 4, 115200),   # CFG-UART1-BAUDRATE
]
LAYERS = 0x07  # RAM | BBR | flash


def ubx(cls, mid, payload=b""):
    body = bytes([cls, mid]) + struct.pack("<H", len(payload)) + payload
    a = b = 0
    for c in body:
        a = (a + c) & 0xFF
        b = (b + a) & 0xFF
    return b"\xb5\x62" + body + bytes([a, b])


def valset():
    p = bytes([0, LAYERS, 0, 0])
    for key, size, val in KEYS:
        p += struct.pack("<I", key) + val.to_bytes(size, "little")
    return ubx(0x06, 0x8A, p)


def frames(buf):
    """Yield (cls, id, payload) for complete UBX frames; return leftover bytes."""
    out = []
    i = 0
    while True:
        j = buf.find(b"\xb5\x62", i)
        if j < 0 or j + 6 > len(buf):
            return out, buf[j:] if j >= 0 else b""
        n = struct.unpack_from("<H", buf, j + 4)[0]
        if j + 8 + n > len(buf):
            return out, buf[j:]
        out.append((buf[j + 2], buf[j + 3], buf[j + 6:j + 6 + n]))
        i = j + 8 + n


def listen(s, secs):
    counts, buf, ack = {}, b"", None
    end = time.time() + secs
    while time.time() < end:
        buf += s.read(4096)
        got, buf = frames(buf)
        for c, m, p in got:
            counts[(c, m)] = counts.get((c, m), 0) + 1
            if c == 0x05 and len(p) >= 2 and p[0] == 0x06 and p[1] == 0x8A:
                ack = "ACK" if m == 0x01 else "NAK"
    return counts, ack


def main():
    port = sys.argv[1]
    s = serial.Serial(port, 38400, timeout=0.2)  # USB CDC: baud ignored
    if "--check" not in sys.argv:
        s.reset_input_buffer()
        s.write(valset())
        _, ack = listen(s, 2)
        print("VALSET:", ack or "no reply")
        if ack != "ACK":
            sys.exit(1)
    counts, _ = listen(s, 10)
    names = {(0x02, 0x15): "RXM-RAWX", (0x02, 0x13): "RXM-SFRBX", (0x01, 0x07): "NAV-PVT"}
    for k, v in sorted(counts.items()):
        print(f"UBX {k[0]:02X}-{k[1]:02X} {names.get(k, ''):10s} x{v}")
    print("raw logging OK" if counts.get((0x02, 0x15)) and counts.get((0x02, 0x13)) else "NO RAW DATA")


if __name__ == "__main__":
    main()
