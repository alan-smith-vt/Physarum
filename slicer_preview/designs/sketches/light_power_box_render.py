"""Blender renders of light_power_box v1 (meshes from designs/light_power_box_check.py).
    python light_power_box_render.py [assembled exploded open]   -> out/light_power_box/<view>.png
"""
import math, os, subprocess, sys
from pathlib import Path
BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'out' / 'light_power_box'
SHOW = dict(top_box=('box',), top_frame=('box', 'frame', 'carrier'), top_both=('box', 'tray'), joint=('box', 'tray'), bay=('box', 'tray'), ribs=('box', 'tray'))   # straight-down views


def scene(view):
    import bpy
    from mathutils import Vector
    sys.path[:0] = [str(ROOT)]
    os.chdir(ROOT)
    from designs import light_power_box as P
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene

    def mat(n, rgb, a=1.0, rough=.4, metal=0.0):
        m = bpy.data.materials.new(n); m.use_nodes = True
        p = m.node_tree.nodes['Principled BSDF']
        p.inputs['Base Color'].default_value = (*rgb, 1); p.inputs['Roughness'].default_value = rough
        p.inputs['Metallic'].default_value = metal; p.inputs['Alpha'].default_value = a
        return m
    smoke = mat('smoke', (.045, .05, .06)); tr = mat('tray', (.10, .11, .13)); green = mat('fr', (.10, .42, .20))
    clear = mat('clear', (.75, .9, 1), .22, .05)
    yellow = mat('y', (.95, .55, .02)); black = mat('k', (.015, .015, .015)); blue = mat('b', (.02, .10, .45))
    red = mat('r', (.7, .02, .02)); steel = mat('s', (.6, .6, .6), 1, .3, 1); dispm = mat('d', (.6, .6, .6))
    lift = dict(tray=(0, 0, 0), box=(0, 0, 0), frame=(0, 0, 0), carrier=(0, 0, 0), cover=(0, 0, 0), bay_cover=(0, 0, 0))
    if view == 'exploded':
        lift = dict(tray=(0, 0, 0), box=(0, 0, 0), frame=(0, 0, 45), carrier=(0, 0, 75), cover=(0, 0, 105),
                    bay_cover=(0, 0, 105))   # all straight up; both covers by the same amount
    if view in ('ribs', 'joint'):
        lift['tray'] = (-42, 0, 0); tr.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.75, .33, .05, 1)
        smoke.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.16, .22, .32, 1)
    ms = dict(tray=tr, box=smoke, frame=green, carrier=green, cover=clear, bay_cover=clear)
    for k, m in ms.items():
        if view in SHOW and k not in SHOW[view]:
            continue
        if view == 'open' and k in ('cover', 'bay_cover'):
            continue
        bpy.ops.wm.ply_import(filepath=str(OUT / f'{k}.ply'))
        o = bpy.context.selected_objects[0]; o.name = k; o.data.materials.clear(); o.data.materials.append(m)
        o.location = lift[k]

    def block(x0, x1, y0, y1, z0, z1, m, bevel=1.0):
        bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        o = bpy.context.object; o.scale = (x1 - x0, y1 - y0, z1 - z0); bpy.ops.object.transform_apply(location=False)
        o.data.materials.append(m)
        if bevel:
            b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 3
        return o

    def cyl(p, q, r, m):
        p, q = Vector(p), Vector(q)
        bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=(q - p).length, location=(p + q) / 2, vertices=48,
                                            rotation=(q - p).to_track_quat('Z', 'Y').to_euler())
        bpy.context.object.data.materials.append(m)

    def tube(pts, r, m):
        cu = bpy.data.curves.new('w', 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r
        sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1); sp.order_u = 3; sp.use_endpoint_u = True
        for a, b in zip(sp.points, pts):
            a.co = (*b, 1)
        o = bpy.data.objects.new('w', cu); sc.collection.objects.link(o); cu.materials.append(m)

    if view != 'exploded' and view not in SHOW:
        block(0, P.AD_W, 0, P.AD_L, P.ZF, P.ZF + P.AD_H, yellow, 3)
        block(16.2, 39.2, P.AD_L, P.AD_L + 2.5, P.ZF + 2.4, P.ZF + 19, black, .5)
        block(P.DX, P.DX + P.DR_W, P.DY, P.DY + P.DR_L, P.ZF, P.ZD, black, .8)
        z = P.ZD + 6
        block(P.CC - 21, P.CC + 21, P.CCY - 28.5, P.CCY + 28.5, z, z + 1.6, blue, 0)
        block(P.CC - 12, P.CC + 2, P.CCY - 12, P.CCY + 14, z + 1.6, z + 10, dispm, .3)
        block(P.CC + 3, P.CC + 19, P.CCY - 8, P.CCY + 10, z + 1.6, z + 17, black, .3)
        for a in (-19, 11):
            block(P.CC + 11, P.CC + 20, P.CCY + a, P.CCY + a + 10, z + 1.6, z + 11, green, .3)
        by = P.CAR_Y0 + 6
        block(P.BKX - 22.5, P.BKX + 22.5, by, by + 1.6, P.BKZ - 10.5, P.BKZ + 10.5, blue, 0)
        for a in (-13, 13):
            cyl((P.BKX + a, by + 1.6, P.BKZ), (P.BKX + a, by + 11, P.BKZ), 4, steel)
        block(P.FUX + 8, P.FUX + 41, P.FUY, P.FUY + P.FU_T, P.ZF, P.ZF + P.FU_H, black, 1.5)
        cyl((P.POT_X, P.YP, P.POT_Z), (P.POT_X, P.YP + P.POT_T, P.POT_Z), 12.5, steel)
        cyl((P.POT_X, P.YP - 20, P.POT_Z), (P.POT_X, P.YP, P.POT_Z), 4.3, steel)
        cyl((P.POT_X, P.YP - 24, P.POT_Z), (P.POT_X, P.YP - 6, P.POT_Z), 11, black)
        w = P.ZF + P.WIRE_Z
        tube([(P.RED_X, P.AD_L, w), (P.RED_X, 125, w), (P.RED_X + 3, 143, w), (40, 143, w), (70, 143, w), (P.FUX + 9, 139, w + 2)], 2.2, red)
        tube([(P.BLK_X, P.AD_L, w), (P.BLK_X, 122, w), (P.BLK_X + 2, 134, w), (62, 134, w), (76, 134, w), (80, 128, w), (100, 126, w)], 2.2, black)
    if view == 'assembled':
        block(P.AD_W / 2 - 43, P.PACK_X, -50, P.AD_L + 13, P.ZF + P.PACK_Z, P.ZF + 103, yellow, 6)

    c = Vector({'assembled': (62, 55, 40), 'exploded': (62, 70, 75), 'open': (66, 70, 18)}.get(view, (52, 69, 15) if view == 'ribs' else (68, 69, 0)))
    d = {'assembled': (.75, -1.0, .75), 'exploded': (.65, -1.0, .8), 'open': (.25, -.55, 1.25)}.get(view, (-.45, -.75, -.9) if view == 'ribs' else (-.9, .25, .8) if view == 'bay' else (-.55, -.75, .95) if view == 'joint' else (0, 0, 1))
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
    dv = Vector(d).normalized(); cam.location = c + dv * 700
    cam.rotation_euler = dv.to_track_quat('Z', 'Y').to_euler()
    cam.data.type = 'ORTHO'; cam.data.ortho_scale = {'assembled': 260, 'exploded': 300, 'open': 225}.get(view, 225 if view == 'ribs' else 180)
    cam.data.clip_end = 5000
    if view in SHOW and view not in ('ribs', 'bay', 'joint'):
        cam.rotation_euler = (0, 0, 0); smoke.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.16, .175, .20, 1)
    for loc, e, sz in (((300, -300, 500), 9e6, 250), ((-400, -100, 400), 4e6, 300), ((100, 500, 300), 3e6, 200)) + ((((-300, -250, -260), 7e6, 120),) if view == 'ribs' else ()):
        l = bpy.data.lights.new('l', 'AREA'); l.energy = e; l.size = sz
        o = bpy.data.objects.new('l', l); sc.collection.objects.link(o); o.location = loc
        o.rotation_euler = (Vector(loc) - c).to_track_quat('Z', 'Y').to_euler()
    wd = bpy.data.worlds.new('w'); sc.world = wd; wd.use_nodes = True
    wd.node_tree.nodes['Background'].inputs[0].default_value = (.85, .88, .92, 1)
    wd.node_tree.nodes['Background'].inputs[1].default_value = .8
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 48; sc.cycles.use_denoising = True
    try:
        pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'OPTIX'; pr.get_devices()
        for dev in pr.devices: dev.use = True
        sc.cycles.device = 'GPU'
    except Exception as ex:
        print('CPU render:', ex)
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = -0.4
    sc.render.resolution_x, sc.render.resolution_y = (1500, 1150) if view not in SHOW or view in ('ribs', 'bay', 'joint') else (1000, 1150)
    sc.render.filepath = str(OUT / f'{view}.png')
    bpy.ops.render.render(write_still=True)


if '--' in sys.argv:
    scene(sys.argv[sys.argv.index('--') + 1])
else:
    for v in sys.argv[1:] or ['assembled', 'exploded', 'open']:
        r = subprocess.run([BLENDER, '-b', '-P', __file__, '--', v], capture_output=True, text=True)
        ok = (OUT / f'{v}.png').exists() and 'Error' not in r.stderr + r.stdout
        print(v, 'ok' if ok else (r.stdout + r.stderr)[-2500:])
