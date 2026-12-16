"""GNSS lead, board end: SparkFun GPS-RTK-SMA (ZED-F9P) pins and the Dupont housings on them (2026-12-16).
Run: python gnss_lead_diagram.py -> gnss_lead.png. Pi end: pi_harness.png (pins 2-12)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch

RIGHT = ['GND', '5V', '3V3', 'TX2', 'RX2', 'CS', 'RX/MOSI', 'TX/MISO', 'SCK']        # top to bottom, USB-C up
LEFT = ['GND', '3V3', 'SDA', 'SCL', 'FENCE', 'RTK', 'PPS', 'RST', 'SAFE', 'INT']
USED = {  # board pin -> (wire colour, face, Pi pin text)
    ('R', 'GND'): ('black', '#111111', 'Pi pin 6 GND'),
    ('R', '5V'): ('red', '#d62728', 'Pi pin 4 5V'),
    ('R', 'RX/MOSI'): ('blue', '#1f5fd6', 'Pi pin 8 TXD GPIO14'),
    ('R', 'TX/MISO'): ('green', '#2ca02c', 'Pi pin 10 RXD GPIO15'),
    ('L', 'PPS'): ('white', '#ffffff', 'Pi pin 12 GPIO18'),
}
HOUSINGS = [('R', 0, 1, '2-pin'), ('R', 6, 7, '2-pin'), ('L', 6, 6, '1-pin')]
XL, XR, DY = 0.0, 7.0, 0.8

f, ax = plt.subplots(figsize=(13, 9))
ax.add_patch(FancyBboxPatch((XL - 0.7, -8.6), XR - XL + 1.4, 10.4, boxstyle='round,pad=0.1', fc='#d8352a', ec='k'))
ax.add_patch(Rectangle((2.9, 1.2), 1.2, 0.7, fc='#bbb', ec='k')); ax.text(3.5, 2.2, 'USB-C', ha='center', fontsize=9)
ax.add_patch(Rectangle((2.3, -4.6), 2.4, 2.6, fc='#ddd', ec='k')); ax.text(3.5, -3.3, 'ZED-F9P', ha='center', fontsize=10)
ax.add_patch(Rectangle((3.2, -9.3), 0.6, 0.8, fc='#d4af37', ec='k')); ax.text(3.5, -9.7, 'SMA antenna', ha='center', fontsize=9)
for side, names, x in (('L', LEFT, XL), ('R', RIGHT, XR)):
    for i, n in enumerate(names):
        y = -i * DY
        if (side, n) in USED:
            cname, fc, pi = USED[(side, n)]
            ax.add_patch(Circle((x, y), 0.28, fc=fc, ec='#2a9d8f', lw=3))
            lab = f'{n}  ({cname})  ->  {pi}'
            kw = dict(weight='bold', color='#1a6b61')
        else:
            ax.add_patch(Circle((x, y), 0.18, fc='#d4af37', ec='#555'))
            lab, kw = n, dict(color='#eee')
        if side == 'L':
            ax.text(x + 0.5, y, n, ha='left', va='center', fontsize=8, **({'color': '#fff'}))
            if (side, n) in USED:
                ax.text(x - 1.2, y, lab, ha='right', va='center', fontsize=10, **kw)
        else:
            ax.text(x - 0.5, y, n, ha='right', va='center', fontsize=8, color='#fff')
            if (side, n) in USED:
                ax.text(x + 1.2, y, lab, ha='left', va='center', fontsize=10, **kw)
for side, a, b, name in HOUSINGS:
    x = XL if side == 'L' else XR
    ax.add_patch(Rectangle((x - 0.45, -b * DY - 0.4), 0.9, (b - a) * DY + 0.8, fc='none', ec='k', lw=2.5, ls='--'))
    ax.text(x + (-0.9 if side == 'L' else 0.9), -a * DY + 0.45, f'Dupont {name}', ha='center', fontsize=8)
ax.text(3.5, 3.4, 'GNSS lead, board end: SparkFun GPS-RTK-SMA seen from above, USB-C up\n'
        'male 0.1" header soldered on; female Dupont terminals; all 5 wires -> one 6-pin Dupont on Pi pins 2-12 (pin 2 empty)',
        ha='center', fontsize=11)
ax.text(3.5, -11.0, 'TX/RX cross over.  Logic is 3.3 V (direct to Pi).  UART1 460800 baud, RAWX + SFRBX on (gnss_config.py).\n'
        'Check each wire for continuity against this before first power-up on the Pi.', ha='center', fontsize=9)
ax.set_xlim(-9, 16); ax.set_ylim(-11.8, 4.3); ax.set_aspect('equal'); ax.axis('off')
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('gnss_lead.png')
plt.savefig(out, dpi=110, bbox_inches='tight')
