"""Mid-360 field of view vs the lidar cage (and LED-post options): what the lidar sees blocked.

    python designs/sketches/lidar_cage_fov_sketch.py   -> out/lidar_cage_fov.png

Lidar frame (mm): origin = mid360s.stl origin (Livox STEP origin, 25.92 above the lidar's bottom face; taken as
the optical centre), Z up, X = connector direction (same X/Z plate axes as cage_v2, plate Z -> here Y).
Field: all azimuths, -7 to +52 deg elevation. Geometry from cage_v2 / cage_dxf: standoffs Ø7 at (±40, ±40), 65 mm
from the base-plate top (the lidar sits on it) -> cross-plate underside 65 - 25.92 = 39.1; cross 3/16" (4.76):
diagonal arms 8 wide, hub Ø30, pads R6 at the corners. LED posts: Ø7 round standoffs, 100 mm up from the plate top.
"""
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from shapely import contains_xy

ORIGIN_UP = 25.92
Z_PLATE0 = 65.0 - ORIGIN_UP            # 39.08 cross-plate underside
Z_PLATE1 = Z_PLATE0 + 3 / 16 * 25.4    # 43.84 top
Z_BASE = -ORIGIN_UP                    # base-plate top
S, R_SO, ARM_W, HUB_R, PAD_R = 40.0, 3.5, 8.0, 15.0, 6.0
POST_LEN = 100.0
EL_MIN, EL_MAX = -7.0, 52.0

corners = [(sx * S, sy * S) for sx in (-1, 1) for sy in (-1, 1)]
mids = [(S, 0), (-S, 0), (0, S), (0, -S)]


def cross(extra_pads=()):
    arms = [LineString([(-S, -S), (S, S)]).buffer(ARM_W / 2, cap_style=2),
            LineString([(-S, S), (S, -S)]).buffer(ARM_W / 2, cap_style=2)]
    pads = [Point(c).buffer(PAD_R) for c in corners]
    extra = []
    for (x, y) in extra_pads:   # a straight spoke from the hub to each new pad (a ring round the edge costs ~4x more)
        extra.append(Point(x, y).buffer(PAD_R))
        extra.append(LineString([(0, 0), (x, y)]).buffer(ARM_W / 2))
    return unary_union(arms + pads + [Point(0, 0).buffer(HUB_R)] + extra)


def block_map(plate, posts, d_az=0.25, d_el=0.25):
    az = np.radians(np.arange(0, 360, d_az))
    el = np.radians(np.arange(EL_MIN, EL_MAX + 1e-9, d_el))
    A, E = np.meshgrid(az, el)
    dx, dy, dz = np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)
    hit = np.zeros(A.shape, int)   # 0 free, 1 standoff, 2 plate, 3 LED post
    up = dz > 1e-6
    for zp in (Z_PLATE0, Z_PLATE1):
        t = np.where(up, zp / np.where(up, dz, 1), np.inf)
        inside = contains_xy(plate, np.nan_to_num(t * dx, posinf=1e6), np.nan_to_num(t * dy, posinf=1e6)) & up
        hit[(hit == 0) & inside] = 2

    def cyl(cx, cy, z0, z1, code):
        # nearest intersection of the ray with a vertical cylinder, within z0..z1
        h = np.hypot(dx, dy)
        ux, uy = dx / h, dy / h
        tc = cx * ux + cy * uy                      # horizontal distance to closest approach
        d2 = cx ** 2 + cy ** 2 - tc ** 2
        ok = (d2 <= R_SO ** 2) & (tc > 0)
        th = tc - np.sqrt(np.maximum(R_SO ** 2 - d2, 0))   # horizontal distance at entry
        z = th * np.tan(E)
        ok &= (z >= z0) & (z <= z1)
        hit[(hit == 0) & ok] = code
    for (cx, cy) in corners:
        cyl(cx, cy, Z_BASE, Z_PLATE0, 1)
    for (cx, cy) in posts:
        cyl(cx, cy, Z_PLATE1, Z_PLATE1 + POST_LEN, 3)
    return np.degrees(az), np.degrees(el), hit


CASES = [
    ('Today: cage + LED posts on the corners', cross(), corners),
    ('LED posts mid-edge (4 extra spokes from the hub)', cross(mids), mids),
]


def main():
    out = Path(__file__).resolve().parents[2] / 'out' / 'lidar_cage_fov.png'
    fig = plt.figure(figsize=(15, 12))
    cmap = matplotlib.colors.ListedColormap(['#f4f4f4', '#555555', '#3b7dd8', '#e07b39'])

    # side section through a corner (diagonal)
    ax = fig.add_subplot(3, 2, 1)
    r_c = S * math.sqrt(2)
    ax.add_patch(plt.Rectangle((-32.4, -ORIGIN_UP), 64.9, 60, fc='#ccc', ec='k', lw=0.6))
    for sgn in (-1, 1):
        ax.add_patch(plt.Rectangle((sgn * r_c - R_SO, Z_BASE), 2 * R_SO, Z_PLATE0 - Z_BASE, fc='#555'))
        ax.add_patch(plt.Rectangle((sgn * r_c - R_SO, Z_PLATE1), 2 * R_SO, 60, fc='#e07b39', alpha=0.7))
    ax.add_patch(plt.Rectangle((-r_c - PAD_R, Z_PLATE0), 2 * (r_c + PAD_R), Z_PLATE1 - Z_PLATE0, fc='#3b7dd8'))
    ax.add_patch(plt.Rectangle((-46, Z_BASE - 6.35), 92, 6.35, fc='#888'))
    for e in (EL_MIN, EL_MAX):
        for sgn in (-1, 1):
            L = 120
            ax.plot([0, sgn * L * math.cos(math.radians(e))], [0, L * math.sin(math.radians(e))], 'r--', lw=1)
    ax.fill_between([0, 120], [0, 0], [0, 0], color='r')
    ax.plot(0, 0, 'r+', ms=12)
    ax.set_xlim(-110, 110); ax.set_ylim(-40, 110); ax.set_aspect('equal')
    ax.set_title('Section on the diagonal (through two corners). Red: -7° / +52° field edges', fontsize=9)
    ax.text(-105, 100, f'optical centre +; cross-plate underside {Z_PLATE0:.1f} mm above it\n'
                      f'plate is in view beyond r = {Z_PLATE0 / math.tan(math.radians(EL_MAX)):.1f} mm', fontsize=8)

    # plan
    ax = fig.add_subplot(3, 2, 2)
    r_in = Z_PLATE0 / math.tan(math.radians(EL_MAX))
    for (name, plate, posts), col in zip(CASES, ('#3b7dd8', '#9b59b6')):
        for g in getattr(plate, 'geoms', [plate]):
            xs, ys = g.exterior.xy
            ax.fill(xs, ys, fc=col, alpha=0.35, ec=col)
    for c in corners:
        ax.add_patch(plt.Circle(c, R_SO, fc='#555'))
    for c in mids:
        ax.add_patch(plt.Circle(c, R_SO, fc='none', ec='#e07b39', lw=2, ls='--'))
    ax.add_patch(plt.Circle((0, 0), r_in, fc='none', ec='r', ls='--'))
    ax.text(0, r_in + 2, 'inside: hidden from the lidar (above 52°)', ha='center', fontsize=7, color='r')
    ax.annotate('+X connector', (60, 0), (45, -8), fontsize=7)
    ax.set_xlim(-60, 60); ax.set_ylim(-60, 60); ax.set_aspect('equal')
    ax.set_title('Plan: today (blue) and with mid-edge spokes (purple, dashed posts)', fontsize=9)

    for i, (name, plate, posts) in enumerate(CASES):
        az, el, hit = block_map(plate, posts)
        ax = fig.add_subplot(3, 1, 2 + i)
        ax.imshow(hit, origin='lower', aspect='auto', cmap=cmap, vmin=0, vmax=3,
                  extent=[az[0], az[-1] + 0.25, el[0], el[-1] + 0.25], interpolation='nearest')
        w = np.cos(np.radians(el))[:, None]                       # solid-angle weight
        tot = (w * np.ones_like(hit)).sum()
        frac = {k: (w * (hit == k)).sum() / tot * 100 for k in (1, 2, 3)}
        ax.set_title(f'{name}: blocked {sum(frac.values()):.1f} % of the field  '
                     f'(standoffs {frac[1]:.1f}, plate {frac[2]:.1f}, LED posts {frac[3]:.1f})', fontsize=10)
        ax.set_xlabel('azimuth, deg (0 = +X connector)'); ax.set_ylabel('elevation, deg')
        ax.set_xticks(range(0, 361, 45))
        print(name, {k: round(v, 2) for k, v in frac.items()}, round(sum(frac.values()), 2))
    handles = [matplotlib.patches.Patch(color=c, label=l) for c, l in
               zip(['#555555', '#3b7dd8', '#e07b39'], ['cage standoffs', 'cross plate', 'LED posts'])]
    fig.legend(handles=handles, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == '__main__':
    main()
