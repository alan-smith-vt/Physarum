"""Blender light render of optic v1 on the light head, lit only by the LED, 2026-12-19.

What it shows: how the light really looks through the printed part (ribs, boss, pillars, buttresses, chamfer,
cable, SMA, vents), not the far-field pattern. Cycles path traces from the camera through the clear resin and off
the mylar to the emitting disc, so these smooth specular paths render cleanly.

Scene (head frame: mm, LED facing +z, cooler contact face z = 0, emitter at z = LES_Z):
  - the head from light_head_renders/head.blend (python light_head_stack_render.py first), with its stud nuts and
    threads replaced: the optic's foot pads sit on the backplate tabs under M2.5 nuts;
  - the optic mesh from designs/light_optic_export.py (python -m designs.light_optic_export), clear-blue resin:
    glass IOR 1.52 with a blue absorption volume; the 0.4 mm lenticular rings as a bump map on the sleeve's outside
    and the cap's underside (they are not in the mesh);
  - mylar on the cone's underside (an analytic cone 0.05 mm under it, 90 % mirror);
  - SMA bulkhead (hex under the boss, thread, flat + spring washer + nut in the counterbore), the helix (Ø27.5 base,
    Ø25 radome, 60 tall) on the flat top, RG316 from the ferrule through the cone slot, under the cone, out under the
    sleeve along -x and down the cooler's side;
  - the emitter: the LED's 30 mm disc as the only light (dark room, black world).
Exposure: each view is saved at several exposures (one render, re-tone-mapped), AgX view transform.

    python light_optic_render.py [--samples 512] [--res 1400] [--views side,above,top,low,cable,close]
        -> light_head_renders/optic_<view>_ev<k>.png, optic_montage.png, optic.blend
"""
import math
import subprocess
import sys
from pathlib import Path

BLENDER = r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
HERE = Path(__file__).resolve().parent
OUT = HERE / 'light_head_renders'
PLY = OUT / 'optic_v1.ply'
HEAD = OUT / 'head.blend'


def arg(name, default):
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    return type(default)(a[a.index(name) + 1]) if name in a else default


SAMPLES = arg('--samples', 512)
RES = arg('--res', 1400)
VIEWS = arg('--views', 'side,above,top,low,cable,close').split(',')
RESIN = arg('--resin', 'blue')        # blue: clear-blue + Tenacious blend; clear: Siraya Ultra-Clear (no tint)
RIDGE_H = arg('--ridge-h', 0.15)      # lenticular ridge height (mm) at the 0.4 pitch; 0.2 = half-round
MYLAR = arg('--mylar', 1)            # 0: no mirror film on the cone (the cone is plain resin)
FROST = arg('--frost', 0.0)           # > 0: the resin as frosted glass of this roughness, rings bump off
TAG = arg('--tag', '')                # output prefix, e.g. clear15 -> optic_clear15_<view>_ev<k>.png
PFX = f'optic_{TAG}_' if TAG else 'optic_'
EVS = (-4.0, -1.0, 2.0)               # exposure stops saved per view [tuned on a test render]
LES_Z = 1.1
LZ = lambda z: z + LES_Z            # noqa: E731  lamp z (mm above the emitter) -> head z
# optic geometry (designs/light_optic_v1.py), lamp frame
R_HOLE, Z_TIP, CONE_JOIN_R = 9.0, 12.0, 37.0
Z_BOSS_BOT, FLOOR, Z_TOP = 40.0, 1.7, 45.0
SCREWS = [(sx * 39.0, sy * 39.0) for sx in (-1, 1) for sy in (-1, 1)]
Z_PAD_TOP = 9.7


def build():
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    sc = bpy.context.scene; col = sc.collection
    for name in [o.name for o in bpy.data.objects if o.name.startswith(('stud_nut', 'stud_thread', 'glass_edges'))]:
        bpy.data.objects.remove(bpy.data.objects[name])

    def mat(name, rgb, metal=0.0, rough=0.5, trans=0.0, ior=1.45, emit=None, emit_s=0.0):
        m = bpy.data.materials.new(name)
        p = m.node_tree.nodes['Principled BSDF']
        p.inputs['Base Color'].default_value = (*rgb, 1); p.inputs['Metallic'].default_value = metal
        p.inputs['Roughness'].default_value = rough; p.inputs['Transmission Weight'].default_value = trans
        p.inputs['IOR'].default_value = ior
        if emit:
            p.inputs['Emission Color'].default_value = (*emit, 1); p.inputs['Emission Strength'].default_value = emit_s
        return m

    def obj(name, bm, m):
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
        o = bpy.data.objects.new(name, me); col.objects.link(o); me.materials.append(m)
        return o

    def smooth(o, angle=40):
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o], selected_editable_objects=[o]):
            bpy.ops.object.shade_auto_smooth(angle=math.radians(angle))
        return o

    def cyl(name, r, z0, z1, xy, m, seg=64):
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=z1 - z0,
                              matrix=Matrix.Translation((*xy, (z0 + z1) / 2)))
        return obj(name, bm, m)

    def tube(name, pts, r, m):
        cu = bpy.data.curves.new(name, 'CURVE'); cu.dimensions = '3D'; cu.bevel_depth = r; cu.bevel_resolution = 6
        cu.use_fill_caps = True
        sp = cu.splines.new('NURBS'); sp.points.add(len(pts) - 1); sp.order_u = 3; sp.use_endpoint_u = True
        for p, q in zip(sp.points, pts):
            p.co = (*q, 1)
        o = bpy.data.objects.new(name, cu); col.objects.link(o); cu.materials.append(m)
        return o

    # ── the emitter: the LES disc is the only light ──
    les = bpy.data.objects['led_les']
    m_les = mat('les_emit', (0.9, 0.85, 0.3), 0.0, 0.5, emit=(1.0, 0.93, 0.78), emit_s=2.0e4)
    les.data.materials.clear(); les.data.materials.append(m_les)

    # ── optic: resin glass + blue absorption + lenticular rings as bump ──
    bpy.ops.wm.ply_import(filepath=str(PLY))
    optic = bpy.context.selected_objects[0]; optic.name = 'optic_v1'
    m = bpy.data.materials.new('clear_blue_resin'); nt = m.node_tree; N = nt.nodes; L = nt.links
    p = N['Principled BSDF']
    p.inputs['Base Color'].default_value = (0.92, 0.96, 1.0, 1); p.inputs['Transmission Weight'].default_value = 1.0
    p.inputs['Roughness'].default_value = FROST if FROST > 0 else 0.02; p.inputs['IOR'].default_value = 1.52
    vol = N.new('ShaderNodeVolumeAbsorption')
    if RESIN == 'clear':                                              # Ultra-Clear: near-neutral, light absorption
        p.inputs['Base Color'].default_value = (1.0, 1.0, 1.0, 1)
        vol.inputs['Color'].default_value = (0.97, 0.98, 1.0, 1); vol.inputs['Density'].default_value = 0.02
    else:
        vol.inputs['Color'].default_value = (0.55, 0.72, 1.0, 1)
        vol.inputs['Density'].default_value = 0.12                   # per mm: ~10 % red loss through 2 mm
    L.new(vol.outputs[0], N['Material Output'].inputs['Volume'])
    geo = N.new('ShaderNodeNewGeometry'); sep = N.new('ShaderNodeSeparateXYZ'); L.new(geo.outputs['Position'], sep.inputs[0])

    def math_node(op, a, b=None, val=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        for k, v in enumerate((a, b)):
            if v is None:
                if val is not None and k == 1:
                    n.inputs[1].default_value = val
            elif isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L.new(v, n.inputs[k])
        return n.outputs[0]

    x, y, z = sep.outputs[0], sep.outputs[1], sep.outputs[2]
    r = math_node('SQRT', math_node('ADD', math_node('MULTIPLY', x, x), math_node('MULTIPLY', y, y)))
    zl = math_node('SUBTRACT', z, LES_Z)

    def ridge(s):                                                     # 0.15 * sqrt(1 - q^2), q = 2 frac(s/0.4) - 1
        q = math_node('SUBTRACT', math_node('MULTIPLY', math_node('FRACT', math_node('DIVIDE', s, 0.4)), 2.0), 1.0)
        return math_node('MULTIPLY', math_node('SQRT', math_node('MAXIMUM', math_node('SUBTRACT', 1.0,
                                                                                         math_node('MULTIPLY', q, q)), 0.0)), RIDGE_H)

    def band(v, lo, hi):
        return math_node('MULTIPLY', math_node('GREATER_THAN', v, lo), math_node('LESS_THAN', v, hi))

    sepn = N.new('ShaderNodeSeparateXYZ'); L.new(geo.outputs['Normal'], sepn.inputs[0])
    vert = math_node('LESS_THAN', math_node('ABSOLUTE', sepn.outputs[2]), 0.3)          # vertical faces only
    # rings: outside of the sleeve + the pillar and buttress faces (everything vertical outside r 41.3)
    m_ring = math_node('MULTIPLY', vert, math_node('MULTIPLY', math_node('GREATER_THAN', r, 41.3), band(zl, 6.5, 37.8)))
    # flutes: inside of the sleeve, a whole number round (N_FLUTE at 0.4 mm on R_FLUTE)
    n_flute = round(2 * math.pi * 40.0 / 0.4); r_flute = n_flute * 0.4 / (2 * math.pi)
    m_flute = math_node('MULTIPLY', vert, math_node('MULTIPLY', band(r, 39.4, 40.4), band(zl, 12.2, 37.0)))
    s_flute = math_node('MULTIPLY', math_node('ADD', math_node('ARCTAN2', y, x), math.pi), r_flute)
    # cap underside rings (the boss is Ø27 now)
    m_cap = math_node('MULTIPLY', band(zl, 42.6, 43.25), band(r, 13.8, 34.0))
    height = math_node('ADD', math_node('ADD', math_node('MULTIPLY', m_ring, ridge(zl)),
                                        math_node('MULTIPLY', m_cap, ridge(r))),
                       math_node('MULTIPLY', m_flute, math_node('MULTIPLY', ridge(s_flute), -1.0)))
    bump = N.new('ShaderNodeBump'); bump.inputs['Distance'].default_value = 1.0
    if FROST <= 0:                                                    # frosted: roughness stands in for the rings
        L.new(height, bump.inputs['Height']); L.new(bump.outputs['Normal'], p.inputs['Normal'])
    optic.data.materials.clear(); optic.data.materials.append(m); smooth(optic, 40)

    # ── mylar on the cone's underside ──
    m_myl = mat('mylar', (0.92, 0.92, 0.94), 1.0, 0.03)
    bm = bmesh.new(); seg = 1024; rows = []                           # fine: ring ridges smear facets into streaks
    for rr in [R_HOLE + (CONE_JOIN_R - 0.3 - R_HOLE) * k / 40 for k in range(41)]:
        zz = LZ(Z_TIP + (rr - R_HOLE) - 0.05)
        rows.append([bm.verts.new((rr * math.cos(2 * math.pi * i / seg), rr * math.sin(2 * math.pi * i / seg), zz))
                     for i in range(seg)])
    for a_, b_ in zip(rows, rows[1:]):
        for i in range(seg):
            bm.faces.new((a_[i], a_[(i + 1) % seg], b_[(i + 1) % seg], b_[i]))
    if MYLAR:
        smooth(obj('mylar', bm, m_myl), 60)
    else:
        bm.free()

    # ── SMA bulkhead + nut stack, helix, RG316 ──
    brass = mat('sma_gold', (0.95, 0.75, 0.35), 1.0, 0.2); steel = mat('sma_steel', (0.7, 0.7, 0.72), 1.0, 0.25)
    black = mat('helix_black', (0.02, 0.02, 0.02), 0.0, 0.5); fep = mat('rg316_fep', (0.55, 0.36, 0.2), 0.0, 0.35)
    zb = LZ(Z_BOSS_BOT)
    cyl('sma_hex', 4.62, zb - 2.0, zb, (0, 0), brass, 6)
    cyl('sma_body', 3.25, zb - 9.0, zb - 2.0, (0, 0), brass)
    cyl('sma_ferrule', 2.3, zb - 19.0, zb - 9.0, (0, 0), brass)
    cyl('sma_thread', 3.17, zb, zb + 11.0, (0, 0), brass)
    cyl('sma_washer', 5.0, zb + FLOOR, zb + FLOOR + 0.6, (0, 0), steel)
    cyl('sma_spring', 4.5, zb + FLOOR + 0.6, zb + FLOOR + 1.3, (0, 0), steel)
    cyl('sma_nut', 4.62, zb + FLOOR + 1.3, zb + FLOOR + 3.3, (0, 0), steel, 6)
    zt = LZ(Z_TOP)
    cyl('helix_base', 13.75, zt, zt + 4.0, (0, 0), black)
    rad = smooth(cyl('helix_radome', 12.5, zt + 4.0, zt + 58.0, (0, 0), black, 96))
    bev = rad.modifiers.new('round', 'BEVEL'); bev.width = 3.0; bev.segments = 6
    zf = zb - 19.0
    tube('rg316', [(0, 0, zf), (-1.5, 0, zf - 2.5), (-6, 0, LZ(17.0)), (-13, 0, LZ(16.4)), (-28, 0, LZ(12.0)),
                   (-44, 0, LZ(7.9)), (-49, 0, LZ(6.0)), (-49.5, 0, LZ(2.0)), (-49.5, 0, -35.0)], 1.25, fep)

    # ── M2.5 screws + nuts on the foot pads ──
    for i, (sx, sy) in enumerate(SCREWS):
        cyl(f'm25_thread{i}', 1.25, LZ(5.6), LZ(Z_PAD_TOP) + 3.0, (sx, sy), steel, 24)
        cyl(f'm25_nut{i}', 2.89, LZ(Z_PAD_TOP), LZ(Z_PAD_TOP) + 2.0, (sx, sy), steel, 6)

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f'{PFX}scene.blend'))

    # ── render: dark room, the LED only ──
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev_type in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = dev_type; prefs.get_devices()
            if any(d.type == dev_type for d in prefs.devices):
                break
        except TypeError:
            pass
    for d in prefs.devices:
        d.use = d.type != 'CPU'
    cy = sc.cycles
    cy.device = 'GPU'; cy.samples = SAMPLES; cy.use_denoising = True
    cy.max_bounces = 32; cy.transmission_bounces = 24; cy.glossy_bounces = 16; cy.diffuse_bounces = 4
    cy.transparent_max_bounces = 16; cy.caustics_reflective = True; cy.caustics_refractive = True
    cy.blur_glossy = 0.0
    sc.view_settings.view_transform = 'AgX'
    sc.world = bpy.data.worlds.new('dark'); sc.world.use_nodes = True
    sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.0
    sc.render.image_settings.file_format = 'PNG'; sc.render.resolution_x = sc.render.resolution_y = RES

    target = Vector((0, 0, LZ(30)))
    views = dict(side=(230, -20, 8, 70), above=(240, -60, 42, 70), top=(250, -90, 72, 70), low=(230, 30, -6, 70),
                 cable=(230, 180, 12, 70), close=(130, -45, 14, 90))
    for name in VIEWS:
        dist, az, el, lens = views[name]
        cam = bpy.data.cameras.new(name); cam.lens = lens; cam.clip_start = 1; cam.clip_end = 5000
        o = bpy.data.objects.new(name, cam); col.objects.link(o)
        a, e = math.radians(az), math.radians(el)
        tgt = Vector((40 * math.cos(math.radians(45)) * 0.5, -40 * math.sin(math.radians(45)) * 0.5, LZ(24))) \
            if name == 'close' else target
        o.location = tgt + dist * Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        o.rotation_euler = (tgt - o.location).to_track_quat('-Z', 'Y').to_euler()
        sc.camera = o
        bpy.ops.render.render()
        img = bpy.data.images['Render Result']
        for k, ev in enumerate(EVS):
            sc.view_settings.exposure = ev
            img.save_render(str(OUT / f'{PFX}{name}_ev{k}.png'), scene=sc)
        sc.view_settings.exposure = 0.0
        print('rendered', name, flush=True)


def montage():
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    rows = [v for v in VIEWS if (OUT / f'{PFX}{v}_ev0.png').exists()]
    fig, axs = plt.subplots(len(rows), len(EVS), figsize=(6 * len(EVS), 6 * len(rows)))
    for i, v in enumerate(rows):
        for k, ev in enumerate(EVS):
            ax = axs[i][k] if len(rows) > 1 else axs[k]
            ax.imshow(mpimg.imread(OUT / f'{PFX}{v}_ev{k}.png')); ax.axis('off')
            ax.set_title(f'{v}, exposure {ev:+.0f} EV', fontsize=11)
    tex = f'frosted (roughness {FROST})' if FROST > 0 else f'lenticular rings {RIDGE_H} mm as bump'
    fig.suptitle(f'Optic v1 on the light head, lit only by the LED (Cycles; {RESIN} resin, '
                 f'{"mylar cone" if MYLAR else "no mylar"}, {tex})', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); out = OUT / f'{PFX}montage.png'; fig.savefig(out, dpi=55); print(out)


if __name__ == '__main__':
    if 'bpy' in sys.modules or Path(sys.executable).name.lower().startswith('blender'):
        build()
    else:
        subprocess.run([BLENDER, '-b', str(HEAD), '-P', __file__, '--', *sys.argv[1:]], check=True)
        montage()
