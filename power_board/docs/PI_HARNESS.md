# Pi harness (J5 -> Pi 5 GPIO): colours LOCKED 2026-10-31

The lead is a KS-PH-MM 10P PH (far plug cut off), each wire spliced to a female Dupont, ~10 cm PH housing to Dupont
housing (v4 box: J5 sits ~15 mm from the Pi header). **J5 pin 1 = the left end, with the board's USB-C sockets up.**
Diagram: `pi_harness.png` (regenerate with `python pi_harness_diagram.py`).

| J5 | Signal | Pi pin | GPIO | Colour |
|---|---|---|---|---|
| 1 | 3V3 | 1 | | red: **leave unconnected for the first boot** |
| 2 | GND | 9 | | black |
| 3 | SDA | 3 | GPIO2 | blue |
| 4 | SCL | 5 | GPIO3 | yellow |
| 5 | LIDAR_EN | 11 | GPIO17 | orange |
| 6 | SW_SENSE | 13 | GPIO27 | green |
| 7 | KEEP_ALIVE | 15 | GPIO22 | purple |
| 8 | LIDAR_FLT (active low) | 16 | GPIO23 | brown |
| 9 | PD_PG (active low) | 18 | GPIO24 | white |
| 10 | BUCK_PG | 22 | GPIO25 | white with a blue stripe |

GPIO5/6 (pins 29/31) stay free for a future tracking-camera trigger.

Power button lead (J4, JST-XH 4, pin 1 = bottom with USB-C up), ~15 cm to the switch pigtail (floor removal slack):
green = C (1), yellow = NO (2), red = LED+ (3), black = LED- (4), white = NC (unused, taped).

## GNSS lead (SparkFun GPS-RTK-SMA, ZED-F9P-05B) -> Pi 5 GPIO, built 2026-12-16

Antenna: SparkFun SPK-6E (GPS-23847) on the SMA. Plan: **PPK** (raw logged on the Pi during the walk, solved
afterwards against CORS base data), **PPS** to discipline the Pi clock (Pi -> lidar over PTP). No live RTK.

Diagrams: `gnss_lead.png` (board end, `python gnss_lead_diagram.py`) and `pi_harness.png` (Pi end, teal = GNSS).
Dupont both ends, female terminals, ~15 cm. Board end: male 0.1" header soldered on (right edge GND..TX/MISO, left
edge PPS); housings 2-pin GND+5V, 2-pin RX/MOSI+TX/MISO, 1-pin PPS. Pi end: one 6-pin housing on pins 2-12
(all free of the J5 harness above), pin-2 slot empty.

| Pi pin | Pi signal | Board pin | Colour |
|---|---|---|---|
| 2 | 5V | (empty slot) | |
| 4 | 5V | 5V | red |
| 6 | GND | GND | black |
| 8 | GPIO14 TXD | RX/MOSI (UART1 RX) | blue |
| 10 | GPIO15 RXD | TX/MISO (UART1 TX) | green |
| 12 | GPIO18 | PPS | white |

Board config (`power_board/tools/gnss_config.py`, saved to flash): UBX-RXM-RAWX + RXM-SFRBX on UART1 and USB at
1 Hz, **UART1 115200 baud** (the Pi must open it at 115200; was 460800 until 2026-12-20; the 1 Hz stream is
~2.7 kB/s, 23 % of 115200; go back up for >= 4 Hz), NMEA still on. `--check` verifies without writing.

Bench test 2026-12-16 over USB-C (COM3), antenna on a windowsill in a storm: 3D fix, 11 SVs, HDOP 0.95; dual band on
all four (GPS L1C/A+L2C, GLONASS L1+L2, Galileo E1+E5b, BeiDou B1I+B2I); PPS LED blinking; RAWX 1/s, SFRBX flowing.
LEDs: PWR on; PPS blinks with a fix; RTK solid = no RTK solution (expected for PPK; blinks float, off fixed);
FENCE solid = no geofence configured (unused).
Rig tests 2026-12-18 (UART + PPS verified on the Pi, weak signal on Pi 5V power still open, lead rebuild with
right-angle headers planned): see `GNSS_TESTS.md`.
Still to do: continuity-check the lead; on the Pi enable UART (`dtparam=uart0=on`), log UBX to a file per session,
PPS on GPIO18 (`dtoverlay=pps-gpio,gpiopin=18`) into chrony.

## Pi config (lidarpi, Debian 13, verified 2026-10-31)

```
dtparam=i2c_arm=on
usb_max_current_enable=1
dtoverlay=gpio-shutdown,gpio_pin=27,gpio_pull=off
dtoverlay=gpio-poweroff,gpiopin=22,active_low=1
```
plus `i2c-dev` in /etc/modules-load.d/i2c-dev.conf (no /dev/i2c-1 without it).
**gpio_pull=off, not down:** with the Pi 5's pull-down on, SW_SENSE (through 10 k from the 100 k / 27 k tap) read LOW with
the switch latched, so gpio-shutdown would never see the switch-off edge. With no pull it reads high on, and the 27 k
holds it low off.
First readings (board A, bank, Pi idle, red on): INA226 at 0x40 (TI, die 0x2260), bus 15.10 V, shunt 2.48 mV = 0.25 A;
EXT5V 5.00 V; throttled 0x0; KEEP_ALIVE (GPIO22) high; BUCK_PG high; PD_PG low (good); LIDAR_EN low.

## Bring-up results, board A (2026-10-31)
- Soft power: 4 of 4 switch-off cycles logged a clean shutdown (logind "System is powering down" -> sync -> board
  cuts 5 V after halt). An unlatch in the first ~8 s of boot (before the kernel's shutdown_button input, ~3.4 s
  kernel time, plus firmware) is a hard cut, by design. Boot to multi-user ~12 s.
- Buck under load: `stress-ng --cpu 4` for 5 min: throttled 0x0 throughout; bank side 15.06 V, 0.48 A, ~7.2 W;
  Pi EXT5V 4.91 V under load (5.00 V idle); SoC 60 °C. The ~90 mV droop is worth splitting into buck vs cable with a
  meter on J2 VBUS before adding heavy USB loads (Pi under-voltage warns below ~4.63 V).
- Tools on lidarpi: i2c-tools, stress-ng; logger ~/pb_log.py (INA226 + EXT5V + throttled + temp every 10 s).
- Lidar eFuse, no load: LIDAR_EN (GPIO17) high -> J3 15.14 V (meter), D3 white on, FLT (GPIO23, Pi pull-up) high,
  +15 mA on the bank side; LIDAR_EN low -> back to the 0.18 V off-state leakage, D3 off. **J3 polarity: left pin +15 V,
  right pin GND (USB-C up): lidar red left, black right.** INA226 bus 15.10 V vs J3 meter 15.14 V.
- Still to do (needs the lidar, office): J3 with the lidar, start peak + no FLT: `python3 ~/lidar_on.py 20` on lidarpi
  (INA226 fast mode, switches GPIO17 on, logs peak / min bus / FLT). The 6.8 ohm current-limit test is optional.
