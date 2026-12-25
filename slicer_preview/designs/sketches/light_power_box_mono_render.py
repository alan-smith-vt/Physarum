"""Blender: the one-piece box standing on its pot face with its tree supports (orange).  [stand|top|cut]"""
import math, subprocess, sys
from pathlib import Path
BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'out' / 'light_power_box'
if '--' not in sys.argv:
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from scipy import ndimage
    from skimage import measure
    from designs.pi_box_export import write_ply
    from designs import light_power_box_mono as M, light_power_box_parts as Q
    v = np.pad(np.load(OUT / 'mono.npy').astype(np.float32), 1)                # (y, z, x) at 0.3
    vt, fc, _, _ = measure.marching_cubes(ndimage.gaussian_filter(v, .5), .5, spacing=(.3,) * 3)
    write_ply(OUT / 'mono.ply', np.stack([vt[:, 2] + M.XL, vt[:, 1] + M.Z0, vt[:, 0]], 1) * [1, -1, 1], fc[:, ::-1])
    S = np.load(OUT / 'trees.npz')['segs']
    t = np.concatenate([Q.cyl((a[0], a[1], a[2]), (a[3], a[4], a[5]), a[6], 10, a[7]) for a in S if np.linalg.norm(a[:3] - a[3:6]) > 1e-4])
    p = t.reshape(-1, 3); write_ply(OUT / 'trees.ply', np.stack([p[:, 0], -p[:, 2], p[:, 1] - M.Y0], 1), np.arange(len(p)).reshape(-1, 3))
    ps = [(v, subprocess.Popen([BLENDER, '-b', '-P', __file__, '--', v], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)) for v in sys.argv[1:] or ['stand']]
    for v, q in ps:
        o = q.communicate()[0]; print(v, 'ok' if 'Saved' in o else o[-1500:])
else:
    import bpy
    from mathutils import Vector
    view = sys.argv[-1]
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    for f, c in (('mono', (.17, .22, .30)), ('trees', (.95, .35, .05))):
        bpy.ops.wm.ply_import(filepath=str(OUT / f'{f}.ply')); o = bpy.context.selected_objects[0]
        m = bpy.data.materials.new(f); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Base Color'].default_value = (*c, 1); b.inputs['Roughness'].default_value = .45; o.data.materials.append(m)
    c = Vector({'stand': (68, -29, 80), 'top': (70, -30, 142)}[view]); d = Vector({'stand': (-.35, -1, .28), 'top': (.05, -1, -.42)}[view]).normalized()
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cam); sc.camera = cam
    cam.location = c + d * 600; cam.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cam.data.type = 'ORTHO'; cam.data.clip_end = 4000
    cam.data.ortho_scale = {'stand': 235, 'top': 165}[view]
    for l, e in (((-250, -500, 400), 9e6), ((400, -400, 60), 5e6), ((60, -500, -200), 3e6)):
        q = bpy.data.lights.new('l', 'AREA'); q.energy = e; q.size = 250; o = bpy.data.objects.new('l', q); sc.collection.objects.link(o); o.location = l
        o.rotation_euler = (Vector(l) - c).to_track_quat('Z', 'Y').to_euler()
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.85, .88, .92, 1)
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 40; sc.cycles.use_denoising = True
    try:
        pr = bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type = 'OPTIX'; pr.get_devices()
        for g in pr.devices: g.use = True
        sc.cycles.device = 'GPU'
    except Exception: pass
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = -.5
    sc.render.resolution_x, sc.render.resolution_y = (1100, 1250) if view == 'stand' else (1500, 1000)
    sc.render.filepath = str(OUT / f'mono_{view}.png'); bpy.ops.render.render(write_still=True)
