"""Blender model of the light head as built on the bench, 2026-12-19 (geometry only, no rig mount, no optic yet).

Stack, LED facing +Z (the cooler is drawn upside down from its PC orientation, contact face at z = 0):
  fan (TL-9015) -> fin stack + 4 heat pipes -> copper base -> MX-4 paste -> CXB3590 LED -> 22 AWG silicone wire
  spacers (the 2 soldered leads + 2 cut snips on the bare corners) -> 50 x 50 x 1 mm borosilicate glass ->
  the cooler's black AM4/Intel backplate, its jogged tabs screwed to the 4 studs of the pre-installed LGA1700 brackets.

Where the numbers come from (tag in each constant's comment):
  [TR]   Thermalright AXP90-X36 spec page + blueprint (download.thermalright.com / thermalright.com product page):
         heatsink 95 x 94.5 x 21 (fin block; 94.5 includes the heat-pipe bends), fan 92 x 92 x 15, 4 x 6 mm pipes,
         fins 0.3 mm on a 1.9 mm pitch. Positions inside the block were measured off the blueprint (12.0 px/mm, checked
         against its 95, 94.5 and 21 dimensions).
  [PHOTO] Thermalright product photos: copper base ~58 x 36, backplate outline (scaled from its AM4 54 x 90 and
         Intel 75 x 75 hole patterns with a perspective correction, +-10 %), bracket and fan shapes.
  [CREE] CXB3590 datasheet p.17: 34.85 square, 1.15 thick (0.55 ceramic), LES 30, dam 32, 4 x 4 pad triangles.
  [USER] user, 2026-12-19: glass 50 x 50 x 1; wire 22 AWG silicone, ~1.6 mm OD assumed; fan holes ~82 mm;
         backplate window 25 x 30, 2.5 thick (its clear insulation pad is ~0.1 and ignored), tabs jogged ~1.5 up so
         tab top to body bottom is 4.0.
  [GUESS] not known: lead direction, which corner is LED+, which way the 25 mm side of the window runs, which
         backplate holes take the studs (drawn: the jogged tabs, on the 78 x 78 LGA1700 pattern), stud height.

The 2D outlines (backplate, brackets, base, fan frame, LED ceramic) are built with shapely in the outer Python,
filleted, and handed to Blender as light_head_renders/_outlines.json.

    python light_head_stack_render.py [--samples 64]
        -> light_head_renders/head_{iso_top,iso_fan,section,top}.png, head_montage.png, head.blend, head.stl,
           head.json (heights and apertures for the optics tracer)
    python light_head_stack_render.py --cone     (needs light_cone_sketch.py's light_cone_renders/cone.json)
        -> light_head_renders/cone_{iso_top,iso_low,side,section}.png, cone_montage.png, cone.blend:
           the October mirror cone + diffuser placed at their design heights over this head (not re-optimised)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
OUT = Path(__file__).resolve().parent / 'light_head_renders'
OUTLINES = OUT / '_outlines.json'


def arg(name, default):
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    return type(default)(a[a.index(name) + 1]) if name in a else default


SAMPLES = arg('--samples', 64)
CONE = '--cone' in sys.argv          # add the October mirror cone + diffuser (light_cone_renders/cone.json) above
PFX = 'cone' if CONE else 'head'
CONE_JSON = Path(__file__).resolve().parent / 'light_cone_renders' / 'cone.json'

# ── cooler, z < 0 (contact face at z = 0) ──
FIN_X, FIN_Y = 95.0, 78.5          # [TR] fin plates 95 long (x); stack depth 78.5 (y) inside the 94.5 with bends
FIN_T, FIN_PITCH = 0.3, 1.9        # [TR] T = 0.3, gap 1.6
FIN_Z0, FIN_Z1 = -5.7, -21.0       # [TR] blueprint side view
BASE_X, BASE_Y, BASE_T = 58.0, 36.0, 2.8   # [PHOTO] x, [TR] y and protrusion
BASE_SCREW = (24.3, 14.4)          # [TR] +-x, +-y (blueprint top view circles)
PIPE_R = 3.0                       # [TR] 6 mm
PIPE_Z_LO, PIPE_Z_HI = -4.3, -14.1 # [TR] side view: base layer, mid-fin layer
PIPE_STRAIGHT, PIPE_END = 39.25, 44.0      # [TR] bend starts at the fin edge; ends 94.5 / 2 - r
PIPES = [(-32.1, -12.1, +1), (-12.1, -4.6, -1), (12.1, 4.6, +1), (32.1, 12.1, -1)]  # [TR] (x high, x low, bend side)
CRIMPED = {(1, 'lo'), (2, 'lo')}   # [TR] pipes 2 and 3 end their base leg in a crimped fill tip
FAN = 92.0; FAN_T = 15.0; FAN_HOLE = 82.5  # [TR] 92 x 92 x 15; [USER] holes ~82, standard 82.5
FAN_BORE = 89.0; FAN_HUB = 38.0; FAN_BLADES = 9   # [PHOTO]
FAN_Z1 = FIN_Z1; FAN_Z0 = FIN_Z1 - FAN_T
STUD = 39.0                        # [USER] CPU-plate screws: 80 mm outer-to-outer, ~78 c-c (2026-12-20)
BRACKET_T = 1.5                    # [PHOTO]

# ── LED stack, z > 0 ──
PASTE = 0.05
LED = 34.85; LED_CER = 0.55; LED_T = 1.15; LES_D = 30.0; DAM_D = 32.0; PAD = 4.0   # [CREE]
LES_Z = PASTE + 1.05               # [GUESS] emitting surface just under the dam top
WIRE_D = 1.6                       # [USER] assumed 22 AWG silicone
GLASS = 50.0; GLASS_T = 1.0        # [USER]
Z_LED_TOP = PASTE + LED_T
Z_GLASS0 = Z_LED_TOP + WIRE_D; Z_GLASS1 = Z_GLASS0 + GLASS_T
BP_T = 2.5                         # [USER] steel (the ~0.1 pad is ignored)
BP_JOG = 1.5                       # [USER] tabs: top face 4.0 above the body's bottom face
BP_BODY = (53.0, 69.0)             # [PHOTO] +-10 %
BP_WIN = (25.0, 30.0)              # [USER] measured; 25 along x [GUESS]: the light's exit aperture
BP_WIN_R = 1.5                     # [PHOTO] window corner radius
BP_BIGHOLE = (18.0, 26.5, 3.5)     # [PHOTO] x, y, radius
BP_NOTCH_R = 4.0                   # [PHOTO] half-round notches mid top/bottom edge
BP_AM4 = (27.0, 45.0)              # AM4 54 x 90 pattern: the flat arms [PHOTO]
BP_ARM_W, BP_TAB_W = 8.0, 10.0     # [PHOTO]
BP_HOLE_R = 2.0
BP_Z0 = Z_GLASS1; BP_Z1 = BP_Z0 + BP_T


# ──────────────────────────── 2D outlines (outer Python, shapely) ────────────────────────────

def outlines():
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union

    def ring(poly, tol=0.02):
        poly = poly.simplify(tol)
        return [list(map(float, p)) for p in list(poly.exterior.coords)[:-1]]

    def fillet(poly, concave, convex):
        return poly.buffer(concave, quad_segs=12).buffer(-concave, quad_segs=12) \
                   .buffer(-convex, quad_segs=12).buffer(convex, quad_segs=12)

    hx, hy = BP_BODY[0] / 2, BP_BODY[1] / 2
    flat, tabs = [box(-hx, -hy, hx, hy)], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            flat.append(LineString([(sx * 20.0, sy * 30.0), (sx * BP_AM4[0], sy * BP_AM4[1])])
                        .buffer(BP_ARM_W / 2, quad_segs=16))
            p0 = (sx * 21.0, sy * 30.0); p1 = (sx * STUD, sy * STUD)
            L = math.dist(p0, p1); u = ((p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L)
            s_exit = min((hx - abs(p0[0])) / abs(u[0]), (hy - abs(p0[1])) / abs(u[1]))
            s_bend = s_exit + 1.0                                   # flat 1 mm past the body edge, then the jog
            flat.append(LineString([p0, (p0[0] + u[0] * s_bend, p0[1] + u[1] * s_bend)])
                        .buffer(BP_TAB_W / 2, cap_style='flat'))
            tabs.append(dict(p0=p0, u=u, s_bend=s_bend, s_end=L, hole=p1))
    plate = unary_union(flat)
    for sy in (-1, 1):
        plate = plate.difference(Point(0, sy * hy).buffer(BP_NOTCH_R, quad_segs=16))
    plate = fillet(plate, 3.0, 1.0)
    win = fillet(box(-BP_WIN[0] / 2, -BP_WIN[1] / 2, BP_WIN[0] / 2, BP_WIN[1] / 2), 0.1, BP_WIN_R)

    brackets = []
    for sx in (-1, 1):
        bx = sx * BASE_SCREW[0]
        g = LineString([(bx, -BASE_SCREW[1]), (bx, BASE_SCREW[1])]).buffer(4.5, quad_segs=16)
        for sy in (-1, 1):
            g = g.union(LineString([(bx, sy * BASE_SCREW[1]), (sx * STUD, sy * STUD)]).buffer(4.0, quad_segs=16))
        brackets.append(ring(fillet(g, 3.0, 0.5)))

    rbox = lambda w, h, r: box(-w / 2, -h / 2, w / 2, h / 2).buffer(-r).buffer(r, quad_segs=12)  # noqa: E731
    return dict(
        bp_plate=ring(plate), bp_window=ring(win), bp_tabs=tabs,
        bp_holes=[[sx * BP_BIGHOLE[0], sy * BP_BIGHOLE[1], BP_BIGHOLE[2]] for sx in (-1, 1) for sy in (-1, 1)]
        + [[sx * BP_AM4[0], sy * BP_AM4[1], BP_HOLE_R] for sx in (-1, 1) for sy in (-1, 1)],
        brackets=brackets, base=ring(rbox(BASE_X, BASE_Y, 3.0)), fan=ring(rbox(FAN, FAN, 4.0)),
        led=ring(rbox(LED, LED, 0.4)))


# ──────────────────────────── Blender ────────────────────────────

def build():
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    G = json.load(open(OUTLINES))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    col = sc.collection

    def mat(name, rgb, metal=0.0, rough=0.5, trans=0.0, ior=1.45, emit=None):
        m = bpy.data.materials.new(name)
        try:
            m.use_nodes = True
        except AttributeError:
            pass
        p = m.node_tree.nodes['Principled BSDF']
        p.inputs['Base Color'].default_value = (*rgb, 1)
        p.inputs['Metallic'].default_value = metal
        p.inputs['Roughness'].default_value = rough
        p.inputs['Transmission Weight'].default_value = trans
        p.inputs['IOR'].default_value = ior
        if emit:
            p.inputs['Emission Color'].default_value = (*emit, 1); p.inputs['Emission Strength'].default_value = 0.6
        m.diffuse_color = (*rgb, 1)
        return m

    M = dict(
        fin=mat('fin_black', (0.025, 0.025, 0.028), 0.6, 0.45),
        pipe=mat('pipe_black_nickel', (0.06, 0.06, 0.065), 0.9, 0.3),
        base=mat('nickel', (0.75, 0.74, 0.72), 1.0, 0.18),
        fan=mat('fan_black', (0.03, 0.03, 0.03), 0.0, 0.55),
        steel=mat('steel', (0.6, 0.6, 0.62), 1.0, 0.3),
        rubber=mat('rubber', (0.01, 0.01, 0.01), 0.0, 0.8),
        bp=mat('backplate_black', (0.02, 0.02, 0.02), 0.3, 0.45),
        paste=mat('mx4', (0.35, 0.35, 0.36), 0.0, 0.7),
        ceramic=mat('ceramic', (0.85, 0.85, 0.82), 0.0, 0.4),
        les=mat('phosphor', (0.85, 0.78, 0.08), 0.0, 0.45, emit=(0.5, 0.45, 0.02)),
        dam=mat('dam', (0.95, 0.95, 0.95), 0.0, 0.3),
        pad=mat('pad', (0.85, 0.7, 0.4), 1.0, 0.25),
        solder=mat('solder', (0.8, 0.8, 0.8), 1.0, 0.2),
        wire_r=mat('wire_red', (0.7, 0.03, 0.03), 0.0, 0.5),
        wire_k=mat('wire_black', (0.03, 0.03, 0.03), 0.0, 0.5),
        glass=mat('borosilicate', (1, 1, 1), 0.0, 0.0, trans=1.0, ior=1.47),
        glass_edge=mat('glass_edge', (0.25, 0.45, 0.6), 0.0, 0.4),
    )

    def obj(name, bm, m):
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new(name, me); col.objects.link(o); me.materials.append(m)
        return o

    def bevel(o, w, seg=3, angle=40):
        md = o.modifiers.new('bevel', 'BEVEL'); md.width = w; md.segments = seg
        md.limit_method = 'ANGLE'; md.angle_limit = math.radians(angle)
        return o

    def smooth(o, angle=35):
        try:
            with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o],
                                           selected_editable_objects=[o]):
                bpy.ops.object.shade_auto_smooth(angle=math.radians(angle))
        except Exception:                                        # noqa: BLE001
            for p in o.data.polygons:
                p.use_smooth = True
        return o

    def box(name, size, center, m, rz=0.0):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation(center) @ Matrix.Rotation(rz, 4, 'Z')
                              @ Matrix.Diagonal((*size, 1)))
        return obj(name, bm, m)

    def cyl(name, r, z0, z1, xy, m, seg=48, r2=None):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r if r2 is None else r2,
                              depth=z1 - z0, matrix=Matrix.Translation((*xy, (z0 + z1) / 2)))
        return obj(name, bm, m)

    def sphere(name, r, c, m, scale=(1, 1, 1)):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=r,
                                  matrix=Matrix.Translation(c) @ Matrix.Diagonal((*scale, 1)))
        return smooth(obj(name, bm, m), 80)

    def prism(name, ring, z0, z1, m):
        bm = bmesh.new()
        f = bm.faces.new([bm.verts.new((x, y, z0)) for x, y in ring])
        r = bmesh.ops.extrude_face_region(bm, geom=[f])
        bmesh.ops.translate(bm, vec=(0, 0, z1 - z0), verts=[g for g in r['geom'] if isinstance(g, bmesh.types.BMVert)])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return obj(name, bm, m)

    def boolean(o, cutter, op='DIFFERENCE', keep=False):
        md = o.modifiers.new('bool', 'BOOLEAN'); md.operation = op; md.object = cutter; md.solver = 'EXACT'
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]):
            bpy.ops.object.modifier_move_to_index(modifier=md.name, index=0)
            bpy.ops.object.modifier_apply(modifier=md.name)
        if not keep:
            bpy.data.objects.remove(cutter)

    def tube(name, pts, r, m, caps=True):
        cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'
        cu.bevel_depth = r; cu.bevel_resolution = 6; cu.use_fill_caps = caps
        sp = cu.splines.new('POLY'); sp.points.add(len(pts) - 1)
        for p, q in zip(sp.points, pts):
            p.co = (*q, 1)
        o = bpy.data.objects.new(name, cu); col.objects.link(o); cu.materials.append(m)
        return o

    # ── fins ──
    n_fin = int(round((FIN_Y - FIN_T) / FIN_PITCH)) + 1
    y0 = -(n_fin - 1) * FIN_PITCH / 2
    fins = [box(f'fin{i}', (FIN_X, FIN_T, FIN_Z0 - FIN_Z1), (0, y0 + i * FIN_PITCH, (FIN_Z0 + FIN_Z1) / 2), M['fin'])
            for i in range(n_fin)]
    with bpy.context.temp_override(active_object=fins[0], selected_editable_objects=fins, object=fins[0]):
        bpy.ops.object.join()
    fins[0].name = 'fins'

    # ── heat pipes: base leg, 3D U-bend, mid-fin leg; round or crimped free ends ──
    zm, dz = (PIPE_Z_LO + PIPE_Z_HI) / 2, (PIPE_Z_LO - PIPE_Z_HI) / 2
    rb = PIPE_END - PIPE_STRAIGHT
    for k, (xh, xl, s) in enumerate(PIPES):
        pts = [(xl, -s * PIPE_END, PIPE_Z_LO), (xl, s * PIPE_STRAIGHT, PIPE_Z_LO)]
        for i in range(1, 32):
            t = math.pi * i / 32
            pts.append((xl + (xh - xl) * (1 - math.cos(t)) / 2, s * (PIPE_STRAIGHT + rb * math.sin(t)),
                        zm + dz * math.cos(t)))
        pts += [(xh, s * PIPE_STRAIGHT, PIPE_Z_HI), (xh, -s * PIPE_END, PIPE_Z_HI)]
        o = tube(f'pipe{k + 1}', pts, PIPE_R, M['pipe']); o.data.splines[0].use_smooth = True
        sphere(f'pipe{k + 1}_hi_end', PIPE_R, pts[-1], M['pipe'])
        if (k, 'lo') in CRIMPED:
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=PIPE_R, radius2=0.7, depth=6,
                                  matrix=Matrix.Translation((xl, -s * (PIPE_END + 3), PIPE_Z_LO))
                                  @ Matrix.Rotation(math.radians(90 * s), 4, 'X'))
            smooth(obj(f'pipe{k + 1}_crimp', bm, M['pipe']))
        else:
            sphere(f'pipe{k + 1}_lo_end', PIPE_R, pts[0], M['pipe'])

    # ── copper base + its 4 pan-head screws (on the contact face, outside the LED) ──
    bevel(prism('copper_base', G['base'], -BASE_T, 0, M['base']), 0.4)
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = (sx * BASE_SCREW[0], sy * BASE_SCREW[1])
            head = sphere(f'base_screw{sx}{sy}', 2.6, (*c, 0), M['steel'], (1, 1, 0.5))
            boolean(head, box('cut', (6, 6, 2), (*c, -1), M['steel']))
            for rz in (0, math.pi / 2):
                boolean(head, box('x', (3.0, 0.6, 1.0), (*c, 1.3), M['steel'], rz))

    # ── LGA1700 brackets behind the base, studs up to the backplate tabs ──
    z_tab0 = BP_Z0 + BP_JOG
    for i, ring in enumerate(G['brackets']):
        bevel(prism(f'bracket{i}', ring, -BASE_T - BRACKET_T, -BASE_T, M['steel']), 0.3)
    for sx in (-1, 1):
        for sy in (-1, 1):
            xy = (sx * STUD, sy * STUD)
            smooth(bevel(cyl(f'stud_knurl{sx}{sy}', 3.0, -BASE_T - BRACKET_T, z_tab0 - 0.8, xy, M['steel'], 48), 0.3))
            cyl(f'stud_washer{sx}{sy}', 3.6, z_tab0 - 0.8, z_tab0, xy, M['rubber'], 48)
            smooth(cyl(f'stud_thread{sx}{sy}', 1.5, z_tab0, z_tab0 + BP_T + 4.5, xy, M['steel'], 24))
            bevel(cyl(f'stud_nut{sx}{sy}', 3.18, z_tab0 + BP_T, z_tab0 + BP_T + 2.4, xy, M['steel'], 6), 0.25)

    # ── fan: rounded frame, flared inlet, hub, 9 swept and twisted blades, 4 struts on the fin side ──
    frame = bevel(prism('fan_frame', G['fan'], FAN_Z0, FAN_Z1, M['fan']), 0.6)
    boolean(frame, cyl('bore', FAN_BORE / 2, FAN_Z0 - 1, FAN_Z1 + 1, (0, 0), M['fan'], 160))
    boolean(frame, cyl('flare', FAN_BORE / 2 + 1.5, FAN_Z0 - 0.01, FAN_Z0 + 2.5, (0, 0), M['fan'], 160,
                       r2=FAN_BORE / 2))
    for sx in (-1, 1):
        for sy in (-1, 1):
            boolean(frame, cyl('h', 2.2, FAN_Z0 - 1, FAN_Z1 + 1, (sx * FAN_HOLE / 2, sy * FAN_HOLE / 2), M['fan'], 32))
    smooth(frame)
    hub = smooth(bevel(cyl('fan_hub', FAN_HUB / 2, FAN_Z0 + 0.6, FAN_Z1 - 2.0, (0, 0), M['fan'], 96), 1.2, 4))
    smooth(bevel(cyl('fan_motor_base', FAN_HUB / 2 + 1.5, FAN_Z1 - 2.0, FAN_Z1, (0, 0), M['fan'], 96), 0.4))
    for a in (45, 135, 225, 315):
        r = math.radians(a + 12)
        smooth(bevel(box(f'strut{a}', (FAN_BORE / 2 - FAN_HUB / 2 + 1, 2.6, 2.0),
                         (math.cos(r) * (FAN_BORE + FAN_HUB) / 4, math.sin(r) * (FAN_BORE + FAN_HUB) / 4,
                          FAN_Z1 - 1.0), M['fan'], r), 0.5))
    r0, r1, nr, nc = FAN_HUB / 2 - 0.5, FAN_BORE / 2 - 1.0, 14, 12
    zc = (FAN_Z0 + FAN_Z1) / 2 - 0.8
    for b in range(FAN_BLADES):
        bm = bmesh.new(); grid = []
        for i in range(nr):
            rr = r0 + (r1 - r0) * i / (nr - 1); q = (rr - r0) / (r1 - r0)
            chord = (13 + 11 * q) / rr                                 # angular chord, rad
            depth = 10.5 - 4.0 * q                                     # axial depth: steeper pitch at the root
            lead = 2 * math.pi * b / FAN_BLADES + 0.45 * q ** 1.4      # forward sweep
            row = []
            for j in range(nc):
                c = j / (nc - 1); ph = lead - c * chord
                row.append(bm.verts.new((rr * math.cos(ph), rr * math.sin(ph),
                                         zc + depth * (c - 0.5) - 1.0 * math.sin(math.pi * c))))
            grid.append(row)
        for i in range(nr - 1):
            for j in range(nc - 1):
                bm.faces.new((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))
        o = obj(f'blade{b}', bm, M['fan'])
        md = o.modifiers.new('thick', 'SOLIDIFY'); md.thickness = 0.8; md.offset = 0
        smooth(o, 60)
    del hub

    # ── LED ──
    prism('paste', G['led'], 0, PASTE, M['paste']).scale = (0.97, 0.97, 1)
    bevel(prism('led_ceramic', G['led'], PASTE, PASTE + LED_CER, M['ceramic']), 0.1, 2)
    smooth(cyl('led_les', LES_D / 2, PASTE + LED_CER, LES_Z, (0, 0), M['les'], 160))
    dam = cyl('led_dam', DAM_D / 2, PASTE + LED_CER, Z_LED_TOP, (0, 0), M['dam'], 160)
    boolean(dam, cyl('dam_in', LES_D / 2, PASTE, Z_LED_TOP + 1, (0, 0), M['dam'], 160))
    smooth(bevel(dam, 0.15, 2))
    h = LED / 2
    for name, sx, sy in (('pad_plus', -1, 1), ('pad_minus', 1, -1)):          # [CREE] top-left and bottom-right
        bm = bmesh.new(); z = PASTE + LED_CER + 0.02
        vs = [bm.verts.new(v) for v in ((sx * (h - 0.4), sy * (h - 0.4), z), (sx * (h - PAD), sy * (h - 0.4), z),
                                        (sx * (h - 0.4), sy * (h - PAD), z))]
        f = bm.faces.new(vs); bmesh.ops.recalc_face_normals(bm, faces=[f])
        if f.normal.z < 0:
            f.normal_flip()
        obj(name, bm, M['pad'])

    # ── wire spacers: leads soldered on the pads, out along the diagonal [GUESS]; snips on the bare corners ──
    zw = Z_LED_TOP + WIRE_D / 2
    for name, sx, sy, m in (('lead_plus', -1, 1, M['wire_r']), ('lead_minus', 1, -1, M['wire_k'])):
        u = Vector((sx, sy, 0)).normalized(); c = Vector((sx * (h - 2.0), sy * (h - 2.0), zw))
        pts = [tuple(c)] + [tuple(c + u * (24 + 4 * math.sin(t * math.pi / 2)) + Vector((0, 0, -4 * (1 - math.cos(
            t * math.pi / 2))))) for t in (0, 0.25, 0.5, 0.75, 1.0)] + [tuple(c + u * 28 + Vector((0, 0, -14)))]
        o = tube(name, pts, WIRE_D / 2, m); o.data.splines[0].use_smooth = True
        sphere(f'{name}_tip', WIRE_D / 2, pts[0], m)
        sphere(f'{name}_solder', 1.6, (c.x - u.x * 0.3, c.y - u.y * 0.3, PASTE + LED_CER + 0.3), M['solder'],
               (1, 1, 0.35))
    for sx, sy in ((1, 1), (-1, -1)):
        u = Vector((sx, -sy, 0)).normalized(); c = Vector((sx * (h - 2.2), sy * (h - 2.2), zw))
        pts = [tuple(c - u * 2.5), tuple(c + u * 2.5)]
        tube(f'snip{sx}{sy}', pts, WIRE_D / 2, M['wire_k'], caps=False)
        for p in pts:                                                 # cut ends: copper strands showing
            n = Vector(p) - c; n.normalize()
            bm = bmesh.new()
            bmesh.ops.create_circle(bm, cap_ends=True, segments=24, radius=WIRE_D / 2 - 0.02,
                                    matrix=Matrix.Translation(p) @ n.to_track_quat('Z', 'Y').to_matrix().to_4x4())
            obj('snip_end', bm, M['wire_k'])
            bm = bmesh.new()
            bmesh.ops.create_circle(bm, cap_ends=True, segments=16, radius=0.32,
                                    matrix=Matrix.Translation(Vector(p) + n * 0.01)
                                    @ n.to_track_quat('Z', 'Y').to_matrix().to_4x4())
            obj('snip_copper', bm, M['pad'])

    # ── glass, with an edge outline so it reads in every view ──
    glass = box('glass', (GLASS, GLASS, GLASS_T), (0, 0, (Z_GLASS0 + Z_GLASS1) / 2), M['glass'])

    def glass_edges():
        old = bpy.data.objects.get('glass_edges')
        if old:
            bpy.data.objects.remove(old)
        e = bpy.data.objects.new('glass_edges', glass.data.copy()); col.objects.link(e)
        e.data.materials.clear(); e.data.materials.append(M['glass_edge'])
        md = e.modifiers.new('wire', 'WIREFRAME'); md.thickness = 0.12; md.use_replace = True
        return e
    glass_edges()

    # ── backplate: one filleted outline (body + AM4 arms + tab roots), real holes, jogged tabs ──
    plate = prism('backplate', G['bp_plate'], BP_Z0, BP_Z1, M['bp'])
    boolean(plate, prism('win', G['bp_window'], BP_Z0 - 1, BP_Z1 + 1, M['bp']))
    for x, y, r in G['bp_holes']:
        boolean(plate, cyl('hole', r, BP_Z0 - 1, BP_Z1 + 1, (x, y), M['bp'], 48))
    bevel(plate, 0.35, 2); smooth(plate, 40)
    for i, t in enumerate(G['bp_tabs']):
        p0, u, w = Vector((*t['p0'], 0)), Vector((*t['u'], 0)), BP_TAB_W
        n = Vector((-u.y, u.x, 0)); L = 3.0                            # length of the bend
        bm = bmesh.new(); secs = []
        ss = [t['s_bend'] - 0.05] + [t['s_bend'] + L * k / 12 for k in range(13)] + [t['s_end']]
        for s in ss:
            q = min(max((s - t['s_bend']) / L, 0), 1); zb = BP_Z0 + BP_JOG * q * q * (3 - 2 * q)
            c = p0 + u * s
            secs.append([bm.verts.new(c + n * a * w / 2 + Vector((0, 0, zb + bz))) for a, bz in
                         ((-1, 0), (1, 0), (1, BP_T), (-1, BP_T))])
        for A, B in zip(secs, secs[1:]):
            for k in range(4):
                bm.faces.new((A[k], A[(k + 1) % 4], B[(k + 1) % 4], B[k]))
        bm.faces.new(secs[0][::-1]); bm.faces.new(secs[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        tab = obj(f'bp_tab{i}', bm, M['bp'])
        tip = cyl(f'bp_tab_tip{i}', w / 2, BP_Z0 + BP_JOG, BP_Z0 + BP_JOG + BP_T, t['hole'], M['bp'], 64)
        boolean(tab, tip, 'UNION')
        boolean(tab, cyl('hole', BP_HOLE_R, BP_Z0 - 1, BP_Z0 + BP_JOG + BP_T + 1, t['hole'], M['bp'], 48))
        bevel(tab, 0.3, 2); smooth(tab, 40)

    # ── the planned optic (--cone): October's traced winner, floating at its design height over the emitter ──
    if CONE:
        C = json.load(open(CONE_JSON)); z0 = LES_Z                    # cone.json heights are above the LED surface
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, segments=192, cap_ends=False, radius1=C['r_hole'], radius2=C['r_rim'],
                              depth=C['z_top'] - C['z_tip'],
                              matrix=Matrix.Translation((0, 0, z0 + (C['z_tip'] + C['z_top']) / 2)))
        dish = obj('mirror_cone', bm, mat('mirror', (0.95, 0.95, 0.95), 1.0, 0.03))
        md = dish.modifiers.new('shell', 'SOLIDIFY'); md.thickness = 1.2; md.offset = 1
        smooth(dish, 60)
        smooth(bevel(cyl('diffuser', C['r_rim'], z0 + C['z_top'] + 1.2, z0 + C['z_top'] + 3.2, (0, 0),
                         mat('opal', (1, 1, 1), 0.0, 0.6, emit=(0.6, 0.6, 0.6)), 192), 0.5))
        for sgn in (-1, 1):                                           # sight lines from the emitter centre
            for r, z, m in ((C['r_hole'], C['z_tip'], M['wire_r']), (C['r_rim'], C['z_top'], M['glass_edge'])):
                tube(f'ray{sgn}{r}', [(0, 0, z0), (sgn * r * 1.25, 0, z0 + z * 1.25)], 0.2, m)

    # ── outputs: blend, stl, json ──
    def to_mesh(o):
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
            bpy.ops.object.convert(target='MESH')

    for o in list(col.objects):
        if o.type == 'CURVE':
            to_mesh(o)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f'{PFX}.blend'))
    if not CONE:                                                    # STL + json describe the head only
        try:
            bpy.ops.wm.stl_export(filepath=str(OUT / 'head.stl'), export_selected_objects=False, global_scale=1.0)
        except Exception as e:                                       # noqa: BLE001
            print('STL export failed:', e)
        json.dump(dict(
            note='mm, LED facing +z, cooler contact face z=0. Tags: see light_head_stack_render.py docstring.',
            les_diameter=LES_D, les_z=LES_Z, dam_diameter=DAM_D, led_top_z=Z_LED_TOP,
            glass=dict(size=GLASS, z0=Z_GLASS0, z1=Z_GLASS1, ior=1.47),
            backplate=dict(z0=BP_Z0, z1=BP_Z1, tab_top_z=BP_Z0 + BP_JOG + BP_T, window=BP_WIN, body=BP_BODY,
                           status='window, thickness, jog measured; outline from photos +-10 %'),
            cooler=dict(fin_block=(FIN_X, 94.5), fan=FAN, bottom_z=FAN_Z0),
        ), open(OUT / 'head.json', 'w'), indent=1)

    # ── render ──
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev_type in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = dev_type; prefs.get_devices()
            if any(dd.type == dev_type for dd in prefs.devices):
                break
        except TypeError:
            pass
    for dd in prefs.devices:
        dd.use = dd.type != 'CPU'
    sc.cycles.device = 'GPU'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'Standard'
    sc.world = bpy.data.worlds.new('studio'); sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.55, 0.57, 0.6, 1)
    sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.8
    for loc, e in (((150, -200, 260), 2.0e6), ((-220, 120, 120), 0.8e6), ((60, 80, -250), 0.6e6)):
        Lt = bpy.data.lights.new('area', 'AREA'); Lt.energy = e; Lt.size = 150
        o = bpy.data.objects.new('area', Lt); col.objects.link(o); o.location = loc
        o.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.render.image_settings.file_format = 'PNG'

    def shot(name, loc, target, w=1400, hgt=1000, ortho=None, up='Y'):   # up: the camera's local axis
        cam = bpy.data.cameras.new(name); cam.clip_start = 0.1; cam.clip_end = 5000
        if ortho:
            cam.type = 'ORTHO'; cam.ortho_scale = ortho
        else:
            cam.lens = 70
        o = bpy.data.objects.new(name, cam); col.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', up).to_euler()
        sc.camera = o; sc.render.resolution_x, sc.render.resolution_y = w, hgt
        sc.render.filepath = str(OUT / f'{PFX}_{name}.png'); bpy.ops.render.render(write_still=True)

    if CONE:
        for o in bpy.data.objects:
            if o.name.startswith('ray'):
                o.hide_render = True
        shot('iso_top', (230, -310, 250), (0, 0, 0))
        shot('iso_low', (250, -300, 40), (0, 0, 8))
        shot('side', (0, -400, 0), (0, 0, 0), 1600, 800, ortho=130)
        for o in bpy.data.objects:
            if o.name.startswith('ray'):
                o.hide_render = False
    else:
        shot('iso_top', (170, -230, 210), (0, 0, -8))
        shot('iso_fan', (190, -210, -190), (0, 0, -12))
        shot('top', (0, 0, 300), (0, 0, 0), 1200, 1200, ortho=105)
    # section on y = 0: every part cut in half by a real boolean; the glass shows as its edge outline
    bpy.data.objects.remove(bpy.data.objects['glass_edges'])
    for o in [o for o in col.objects if o.type == 'MESH']:
        to_mesh(o)
        boolean(o, box('half', (400, 200, 400), (0, -100, 0), M['bp']))
    glass_edges()
    shot('section', (0, -300, 6 if CONE else -2), (0, 0, 6 if CONE else -2), 1600, 700, ortho=120 if CONE else 62)


def montage():
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(18, 13))
    if CONE:
        C = json.load(open(CONE_JSON))
        keys = ('iso_top', 'iso_low', 'side', 'section')
        titles = dict(iso_top='mirror cone + opal diffuser over the head', iso_low='from the side, low: mirror underside',
                      side='elevation, orthographic, 130 mm wide',
                      section='section at y = 0, 120 mm wide\nfrom the emitter centre: red = hole edge, blue = rim')
        sup = (f'Planned optic (October trace winner, not re-optimised for this head): mirror cone {C["alpha"]} deg, '
               f'hole Ø{2 * C["r_hole"]:.0f} at {C["z_tip"]:.0f} mm, rim Ø{2 * C["r_rim"]:.0f} at {C["z_top"]:.1f} mm '
               f'above the LED, opal disc on top')
    else:
        keys = ('iso_top', 'iso_fan', 'top', 'section')
        titles = dict(iso_top='LED side: backplate over glass over LED', iso_fan='fan side (TL-9015)',
                      top='top, orthographic: 25 x 30 window over the 30 mm emitter',
                      section='section at y = 0, orthographic, 62 mm wide (glass drawn by its edges)')
        sup = ('Light head as built 2026-12-19: AXP90-X36 Black + CXB3590 + 1.6 mm wire spacers + 50 mm glass '
               '+ backplate (window, thickness and jog measured; outline from photos)')
    for ax, k in zip(axs.flat, keys):
        ax.imshow(mpimg.imread(OUT / f'{PFX}_{k}.png')); ax.axis('off'); ax.set_title(titles[k], fontsize=13)
    fig.suptitle(sup, fontsize=14)
    fig.tight_layout(); out = OUT / f'{PFX}_montage.png'; fig.savefig(out, dpi=80); print(out)


if __name__ == '__main__':
    if 'bpy' in sys.modules or Path(sys.executable).name.lower().startswith('blender'):
        build()
    else:
        OUT.mkdir(exist_ok=True)
        json.dump(outlines(), open(OUTLINES, 'w'))
        subprocess.run([BLENDER, '-b', '--factory-startup', '-P', __file__, '--', *sys.argv[1:]], check=True)
        montage()
