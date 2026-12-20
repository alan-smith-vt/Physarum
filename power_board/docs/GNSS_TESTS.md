# GNSS on the rig: tests 2026-12-18, open questions, next steps

Hardware, pin map and board config: `PI_HARNESS.md`, section "GNSS lead". Plan stays PPK (raw on the Pi, solved
later against CORS) + PPS to the Pi clock. This note is what we learned getting it to work on the rig.

## Summary

- **Module, antenna, cable: good.** Outdoors on USB power, with the rig powered and the antenna near its in-case
  position: 71 signals tracked, 35 at >= 35 dB-Hz, top-4 mean 46.8 dB-Hz, 3D fix, HDOP 0.61.
- **Pi UART link: good.** Board -> Pi RX and Pi TX -> board both work at 460800; the Pi copy of the stream matched
  the USB copy frame for frame, 0 bad UBX / NMEA checksums.
- **PPS -> GPIO18: works.** 60 pulses in 60 s at 12:08 while fixed; pulses stop when the fix is lost (expected).
- **Open: the first rig walk was ~15-20 dB too weak** with the board powered from the Pi 5V pin. Lead suspect:
  noise conducted on the Pi 5V line. Not yet tested (see "Next outdoor test").
- **The Dupont lead is not field-worthy.** Straight headers bent to 90 deg leave the housings loose; GND and PPS
  wires came out during handling. Being redone with proper right-angle headers (below).

## Test log

All times are laptop time, 2026-12-18 (the Pi clock read 2026-12-10 that morning; no network time on the rig).

1. **Wiring check on the Pi, indoors.** UART0 is not enabled at boot yet, so loaded at runtime
   (`sudo dtoverlay uart0-pi5`, gone on reboot). NMEA + RAWX/SFRBX arrived at 460800 (the flash config held);
   UBX-MON-VER poll answered (`EXT CORE 1.00`), so Pi TX -> board RX works too. No fix indoors, so no PPS.
2. **Rig walk outdoors, board on Pi 5V, laptop left behind** (`tools/gnss_walk.py`, 16 min, data on lidarpi in
   `~/gnss_test/walk_20261210_1143/`). No fix at all. Signals seen in ~8% of GSV messages, 1-2 SVs at a time,
   17-33 dB-Hz. Lidar not running. Antenna ~10 cm above the lidar, lidar ~5-10 cm above the printed housing
   (Pi + power supply), clear sky view. 2 stray PPS edges with no fix: glitches from the loose pin.
   `UBX-MON-RF` earlier, indoors: antenna status/power "don't know" (this board has no antenna supervisor),
   AGC ~13% of max (energy at the input), jamming indicator 4-11 of 255.
3. **USB-C to the laptop, deep indoors and at an office window:** 0-6 faint SVs. Expected; coated glass blocks
   nearly everything. Not informative.
4. **USB-C, outdoors, laptop page (`tools/gnss_gui.py`):** fix in about a minute of open sky; 49 SVs seen, 22 at
   >= 35, best 47, top-4 45.2 dB-Hz, 12 used, HDOP 0.61. Same module, antenna and cable as the walk.
5. **USB-C power + Pi UART at once** (red 5V wire OFF the Pi; GND, TX, RX, PPS on). Rig powered, guts out of
   the case, antenna moved near its in-case spot: no drop. Peak 12:06, both sources identical (71 seen, 35 at
   >= 35, top-4 46.8). Went back inside ~12:07:30; signal faded and the fix was lost ~12:08:45, PPS tapered with
   it. The Pi stream stopped at 12:07:40 (cause unknown: possibly the GND wire coming out, or Ethernet); the USB
   stream stopped 12:10:30. Captures: `power_board/gnss_logs/` (laptop, not in git).

Logger bug found and fixed: the first version of `gnss_gui.py` kept reporting the last fix and PPS count after a
stream stopped, so the summary CSV of test 5 shows a "fix" until 12:54. Read the raw files for that run; the CSV
after 12:07:40 (Pi) / 12:10:30 (USB) is stale. The page and CSV now show "NO DATA" / a `stale` column.

## Why the walk was weak: what is ruled out

| Suspect | Status |
|---|---|
| Module / antenna / SMA cable | Ruled out (test 4, 5) |
| UART wiring | Ruled out (test 1, 5) |
| Power *amount* from the Pi | Unlikely: the receiver never reset or stalled on Pi power; antenna draws ~10-20 mA |
| Lidar | Ruled out for the walk: it was not running |
| Radiated noise from the rig electronics at the mount spot | Not seen in test 5 (rig on, antenna near its spot) |
| **Noise conducted on the Pi 5V line** | **Open, lead suspect**: the one thing that differs between the bad walk and test 5 |
| Closed case vs. open guts | Open, minor |

## Next outdoor test (about 5 min, laptop + Pi + Ethernet together, `gnss_gui.py` page)

1. Board on USB-C power, wait for a steady fix around 45 dB-Hz.
2. Red wire back on Pi pin 4, then unplug USB-C. Pi column keeps running. A drop toward 30 dB-Hz = Pi 5V noise.
3. (Optional) Case closed, antenna in its walk position, still on Pi power.

Do not run both 5V sources into the board at once (Pi pin 4 and USB-C): not yet checked whether the board has a
diode between them.

If the Pi 5V line is the cause, in order of effort:
- Power the board from its USB-C port off a power bank or the rig's own 5V supply (no soldering).
- Filter at the board end: ferrite bead **in series** on the 5V wire (leaded bead rated near 1 GHz; clip-on
  ferrites do little at GNSS frequencies unless looped 2-3 turns), plus capacitors **across** 5V-GND at the
  header: 10-47 uF electrolytic/tantalum (mind polarity) + 100 nF ceramic, optionally 10-100 pF. Short legs.
- Board 3V3 pin as a power input: do not, until the SparkFun schematic says that pin is an input
  (it may be the regulator output for the UART2 radio header).

## Lead rebuild (planned)

Desolder the bent straight headers and fit right-angle headers. The header was soldered along every pad, so cut
the plastic strip and remove pins one at a time (iron + wick or pump); only GND, 5V, RX/MOSI, TX/MISO and PPS need
right-angle pins back. After rebuilding: continuity check end to end, secure housings (tape or hot glue), then a
wiggle test with `gnss_gui.py` running (Link UBX/NMEA bad counts on the Pi column must stay 0).

GND is required on the rig. In test 5 the UART ran without the GND wire only because USB-C tied the grounds
through the laptop.

## Other board pins

RX2/TX2 + 3V3/GND = UART2, meant for RTK corrections (RTCM in from a radio/NTRIP on a rover, RTCM out on a base),
38400 baud by default. Not used for PPK; only needed for live RTK.

## Pi side, still to do

- Make UART0 and PPS permanent: `dtparam=uart0=on` and `dtoverlay=pps-gpio,gpiopin=18` in
  `/boot/firmware/config.txt` (today both were loaded at runtime and are gone after reboot; PPS shows as `pps1`).
- PPS into chrony; the Pi clock was 8 days behind on 2026-12-18.
- Log UBX per recording session in the recorder (RigSolve-recorder), replacing `tools/gnss_walk.py`.

## 2026-12-19 (evening, desktop)

- Window test, antenna just outside an office window: Pi 5V then USB-C power, 3 min each, same spot. Both weak
  and no fix: top-4 ~28 dB-Hz, best 29-32, 3-11 SVs seen. The spot limits it, so no A/B on power; but the same
  29-32 dB-Hz showed on Pi power, so a steady 15-20 dB penalty from the Pi 5V line would have hidden them.
- Pi TX -> board RX: after the rewiring back to the normal scheme the board answers UBX-MON-VER over the Pi UART
  (`EXT CORE 1.00 (9e1716)`), so that direction works. UBX-MON-RF polls get no reply over the UART (before and after);
  the 12-18 MON-RF reading may have come over USB. Untested which.
- 57 PPS edges with no fix after the cable shuffle, then none: handling glitches on the loose PPS wire.
- Live view for walking: `tools/gnss_live.py` on the Pi + the GNSS View phone app (LensAndroid `gnssview/`).
- **Outdoor walk on Pi 5V, board in the rig (23:07-23:11 EST, live view on the phone):** no fix in 290 epochs; peak
  best 31 / top-4 30 dB-Hz, then mostly 1 SV at ~18; never more than 7 seen, none >= 35. Log: `gnss_logs/2026-12-19/pi/`.
- **Board alone, USB-C to the desktop, same window spot, Pi powered off (3 min):** fix in < 30 s, 163 of 179 epochs
  fixed (DGNSS from ~2 min), 12 used, 24-30 seen, best 40-42, top-4 ~39 (peak 42.2), 5-10 SVs >= 35.
  About +11 dB and 3x the satellites vs the same spot on Pi power. **The rig electronics are the problem; the
  board, antenna and cable are fine.** Next, at the same spot: (A) USB power + Pi on with GND/TX/RX/PPS only;
  (B) A + red 5V on, USB off; (C) board alone on USB next to the running Pi in its in-case position. That splits
  conducted 5V noise, ground/UART-coupled noise and radiated noise.
- **Board outside the case, ~1.5 ft crimped lead to the Pi (all 5 wires, Pi 5V), on the battery side (00:14 EST
  12-20):** 3D fix, 12 used, 26-28 seen, best 35-37, top-4 ~34, HDOP ~0.7, PPS 9-10/10 s. So the board works on
  Pi power once it is out of the Pi / power-board side of the case: the noise is radiated/near-field inside the case,
  not (mainly) conducted on the 5V line. Still ~5 dB under the board alone (39), not yet a like-for-like spot.
  *Correction (same night):* the "6-7 % bad NMEA" first reported here was a bug in `gnss_live.py`'s counter (it
  split the mixed stream on newlines, so pieces of binary RAWX frames holding '$' / '*' bytes counted as bad NMEA).
  Re-checked with a proper UBX/NMEA framer, every log is clean: unbraided 1.5 ft lead at 460800 (2259 UBX / 7731
  NMEA), braided at 460800, braided at 115200: **0 bad frames**. The braid and the switch to 115200 (done over the
  Pi UART with CFG-VALSET, saved to flash; scripts updated) were not needed but are harmless; 115200 has room for
  the 1 Hz stream (~2.7 kB/s, 23 %). `gnss_live.py` now frames the stream properly (live: 1712 good, 0 bad / 60 s).
- The Pi clock reset to the last shutdown time after the reboot (no RTC battery / no network time): set by hand.

## Tools

- `tools/gnss_config.py COM4 [--check]`: write / verify the board config (port number varies; COM3 on
  2026-12-16, COM4 on 2026-12-18; COM3 is the laptop's Intel AMT port on this machine).
- `tools/gnss_gui.py COM4 <outdir> [ssh_host]`: live page at http://127.0.0.1:8770, USB and Pi UART side by side
  (signal per satellite, fix, link checksums, PPS count), raw + 1 Hz CSV logging. Needs pyserial on the laptop.
- `tools/gnss_walk.py <outdir> <minutes> <pps_sysfs_dir>`: runs on the Pi, detached (`setsid nohup`), for walks
  without the laptop. Needs the UART0 and PPS overlays loaded.
- `tools/gnss_live.py [port] [log_dir]`: runs on the Pi, detached; serves a 1 Hz JSON snapshot (fix, used/seen,
  HDOP, PPS rate, per-satellite el/az/CN0) at `http://10.42.0.1:8771/status` for the GNSS View app, and appends the
  raw stream to `<log_dir>/live_*.ubx`. Loads the UART0 / PPS overlays itself if missing. Start:
  `setsid nohup python3 ~/gnss_live.py 8771 ~/gnss_test > ~/gnss_live.out 2>&1 < /dev/null &`
  (kill with `pkill -f "^python3 /home/lidar/gnss_live"`, not `pkill -f gnss_live.py`, which matches the ssh shell).
