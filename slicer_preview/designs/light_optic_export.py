"""Export light_optic_v1 as a mesh in the light head's frame, for Blender light renders (2026-12-19).

    python -m designs.light_optic_export      (from slicer_preview/)
        -> designs/sketches/light_head_renders/optic_v1.ply

Head frame (designs/sketches/light_head_stack_render.py): mm, LED facing +z, cooler contact face at z = 0, emitter
surface at z = LES_Z. Print -> lamp: X = x - HALF, Y = z - HALF, lamp z = Z_TOP - y; head z = lamp z + LES_Z.
The ridges are switched off here (0.15 mm rings would need ~50 um voxels over the whole part); the render puts them
back as a bump map on the sleeve's outside and the cap's underside. Marching cubes on a lightly smoothed occupancy
grid at VOX mm.
"""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from skimage import measure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from designs import light_optic_v1 as O                          # noqa: E402
from designs.pi_box_export import write_ply                      # noqa: E402

VOX = 0.2
LES_Z = 1.1                                                      # light_head_stack_render: PASTE + 1.05
OUT = Path(__file__).resolve().parent / 'sketches' / 'light_head_renders' / 'optic_v1.ply'


def main():
    O.RIDGES = False
    O.NEEDLES = False
    h = VOX; n_xz = int(np.ceil(2 * O.HALF / h)); n_y = int(np.ceil(O.SIZE_Y / h))
    xs = ((np.arange(n_xz) + 0.5) * h)[None, :]; zs = ((np.arange(n_xz) + 0.5) * h)[:, None]
    vol = np.zeros((n_y + 2, n_xz + 2, n_xz + 2), np.float32)
    for j in range(n_y):
        vol[j + 1, 1:-1, 1:-1] = np.broadcast_to(O.optic(xs, (j + 0.5) * h, zs), (n_xz, n_xz))
    vol = ndimage.gaussian_filter(vol, 0.6)
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5, spacing=(h, h, h))
    y, z, x = (verts[:, k] - h for k in range(3))                # vol axes (y, z, x), padded by one cell
    head = np.stack([x - O.HALF, z - O.HALF, O.Z_TOP - y + LES_Z], 1)
    faces = faces[:, ::-1].copy()                                # outward (solid = 1 inside); the map is a rotation
    OUT.parent.mkdir(exist_ok=True)
    write_ply(OUT, head, faces)
    print(f'{OUT}: {len(head):,} verts, {len(faces):,} faces; z {head[:, 2].min():.1f}..{head[:, 2].max():.1f}')


if __name__ == '__main__':
    main()
