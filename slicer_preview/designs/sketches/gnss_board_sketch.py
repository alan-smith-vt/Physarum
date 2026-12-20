"""SparkFun GPS-RTK-SMA (ZED-F9P, GPS-16481) as mounted on the rig: SMA up. For the GNSS shell.

    python designs/sketches/gnss_board_sketch.py   -> out/gnss_board_sketch.png

Source: SparkFun "SparkFun-GPS-RTK-SMA-ZED-F9P_Board_Dimensions.png" (CC BY-SA 4.0), inches -> mm. Board 1.70 sq,
holes on a 1.50 square (0.10 in from each edge). Positions of the SMA, USB-C and header pads were scaled off that
drawing (528 px/in), so +-0.5 mm.
User view (2026-12-20): the drawing rotated 90 deg counter-clockwise: its SMA edge up, USB-C bottom right, the
PPS header row on the right. Board frame: origin at the centre, x right, y up, mm.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

IN = 25.4
B = 1.70 * IN / 2          # 21.59
HOLE = 1.50 * IN / 2       # 19.05
HOLE_D = 0.125 * IN        # ~3.2 (M2.5 clearance)


def from_drawing(px, py):
    """Drawing pixel (x right, y down) -> user frame (drawing rotated 90° CCW)."""
    dx = (px - 1256.5) / 528 * IN * 1.13 / 1.13       # drawing x from the board centre, mm
    dy = (621.0 - py) / 528 * IN                        # drawing y up from the board centre, mm
    return -dy, dx


def main():
    out = Path(__file__).resolve().parents[2] / 'out' / 'gnss_board_sketch.png'
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.add_patch(Rectangle((-B, -B), 2 * B, 2 * B, fc='#1b5e20', ec='k', alpha=0.25))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax.add_patch(Circle((sx * HOLE, sy * HOLE), HOLE_D / 2, fc='w', ec='k'))
    # SMA (antenna): drawing centre y ~668 px -> user x; body beyond the edge ~7.7 mm, thread Ø6.35
    ant_x, _ = from_drawing(0, 668)
    ax.add_patch(Rectangle((ant_x - 3.2, B), 6.4, 7.7, fc='#c9a227', ec='k'))
    ax.add_patch(Rectangle((ant_x - 4.0, B - 3.0), 8.0, 3.0, fc='#c9a227', ec='k', alpha=0.6))
    ax.text(ant_x, B + 9, f'SMA antenna (x {ant_x:+.1f})', ha='center')
    pps_x, _ = from_drawing(0, 862)
    ax.add_patch(Rectangle((pps_x - 3.2, B), 6.4, 7.7, fc='none', ec='#c9a227', ls='--'))
    ax.text(pps_x, B + 9, 'PPS SMA footprint\n(unpopulated?)', ha='center', fontsize=8, color='#8a6d00')
    # USB-C: drawing left edge, 717..897 px -> user bottom edge
    x0, _ = from_drawing(0, 897); x1, _ = from_drawing(0, 717)
    ax.add_patch(Rectangle((x0, -B - 1.3), x1 - x0, 8.2, fc='#888', ec='k'))
    ax.text((x0 + x1) / 2, -B - 4, f'USB-C (x {x0:+.1f} .. {x1:+.1f})', ha='center')
    # header rows: drawing top row -> user LEFT edge, drawing bottom row -> user RIGHT edge
    top_row = ['GND', '5V', '3V3', 'TX2', 'RX2', 'CS', 'RX/MOSI', 'TX/MISO', 'SCK']
    bot_row = ['GND', '3V3', 'SDA', 'SCL', 'FENCE', 'RTK', 'PPS', 'RST', 'SAFE', 'INT']
    used = {'GND', '5V', 'RX/MOSI', 'TX/MISO', 'PPS'}
    for i, name in enumerate(top_row):
        _, y = from_drawing(1098 + 53 * i, 0)
        c = '#d9534f' if name in used else '#555'
        ax.add_patch(Circle((-B + 1.3, y), 0.9, fc=c))
        ax.text(-B + 3, y, name, va='center', fontsize=7, color=c)
    for i, name in enumerate(bot_row):
        _, y = from_drawing(1098 + 53 * i, 0)
        c = '#d9534f' if (name in used and not (name == 'GND')) else '#555'
        ax.add_patch(Circle((B - 1.3, y), 0.9, fc=c))
        ax.text(B - 3, y, name, va='center', ha='right', fontsize=7, color=c)
    ax.text(-B - 1, 0, 'header row 1\n(GND 5V RX TX\nof the lead)', ha='right', va='center', fontsize=8, color='#d9534f')
    ax.text(B + 1, 0, 'header row 2\n(PPS of the lead)', ha='left', va='center', fontsize=8, color='#d9534f')
    ax.text(0, -2, f'board {2 * B:.2f} square\nholes {2 * HOLE:.2f} c-c, M2.5\n10 mm back-of-board to wire tops',
            ha='center', fontsize=9)
    ax.set_xlim(-38, 38); ax.set_ylim(-32, 38); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    ax.set_title('GPS-RTK-SMA as mounted (SMA up), from SparkFun\'s drawing. Red = pins the Pi lead uses')
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches='tight')
    print(out, 'antenna x', round(ant_x, 1), 'usb', round(x0, 1), round(x1, 1))


if __name__ == '__main__':
    main()
