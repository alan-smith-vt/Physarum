# Colour lane handoff (2026-10-29)

## Delivered
laptop:D:\TetherWork\_rigsolve-review\orch5\colour\
- `ihp_manualcorr_coloured_step10.ply` (copy for showoff2)
- `v1\out\`: the source is labelled **"manual: corridor correction"**. The cloud is clean2's `ihp_manualcorr_cleaned_full.ply`, 54,283,298 pts, traj `rigsolve-orch5\runs\corr_user\g1b\traj_solved.tum`, FE `fetilt_vio_g15`.
  - `*_full.ply`, `*_step10.ply` (5,428,330 pts, every 10th point): v1.1 frame, x y z intensity t scan red green blue.
  - `*_full_utm.laz/.pco`, `*_step10_utm.laz/.pco`: EPSG:32619, **approximate, phone GPS** georef. pco = the user's PCO-dev (home:E:\GitClones\PCO-dev), with the same settings as the earlier ihp pco.
- Coverage: **96.0 % coloured, 4.0 % neutral grey (190)**, i.e. points no photo saw.

## Method
This is a port of the user's PSViewer `posewalk_toolkit/rig/fusion/gopro_colorize_gpu.py` (laptop:D:\Repos\PSViewer).
- Camera model: T_I_C = T_I_L(io) @ T_L_C, using E:/RigSolveData/calib/gopro-lidar-calib.json (dvlc, 2026-10-19, the mount used on ihp).
- Roll is levelled to gravity and pitch comes from the XMP PosePitchDegrees.
- Occlusion and masking: z-buffer at 2048 px with the depth-edge skip, people/rig masks plus sky masks, and normals pointed toward the scanner.
- Photo choice: score = dist/cos² × (1 + |Δt|/120 s), which prefers photos taken near the point's own scan time. Radius is 60 m.
- Run time: ~5 min on the 4090 for colouring, ~6 min end to end.

## Time offset (estimated)
- Photo times come from EXIF DateTimeOriginal+SubSec (`photo_poses_full.csv`). The camera clock was set over BLE from the NTP-synced Pi.
- Check: `offset_sweep.py` ran on 100 moving/turning photos over ±1.5 s at 0.05 s steps, using the local lidar map from 6 s around each photo. Two scores: NMI on intensity and an edge NCC.
- Result: the global peak is 0.00 / −0.05 s, and the per-photo median is −0.05 s. **Used dt = 0**; the possible error is ≤ 4 cm at walking speed.
- Files: runs\offset_s2\res.json/.npz.

## Georef (orch5 accepted)
- v1.1→UTM: 2D rigid fit of traj_solved to phone_gps.csv (hacc<5 m, 432 fixes, median residual 1.8 m). **Yaw +150.16° ±0.11°**, against the plans' +151.71°.
- PSViewer's common_to_map.json does NOT fit the current common frame: it lands ~118 m off the GPS. The old UTM pco is therefore likely misplaced. This is a question for the user.
- File: ref\v11_to_utm_gps.json (also in the repo as tools/colour/ihp_v11_to_utm_gps.json).

## Known issues
- Bluish tint on some ground patches, mostly outdoors. It does not change with radius (60 vs 25 m), so it may come from the sky-mask coverage (227 photos only) or from real shade. Not resolved.
- In colourise.py and offset_sweep.py, `T_I_C` imports rigsolve from the clean2 checkout path.

## Code / rerun
- Branch lane/colour on home E:/GitServer/RigSolve.git, under `tools/colour/`.
- To rerun: `code\run_colour.cmd` with env CLOUD, OUT, NAME, DT, LABEL, CARGS. Use a Tether run_job.
- Venvs: my own `.venv` (laspy, lazrs, open3d, pyproj; also runs PCO-dev) plus `rigsolve-g1b-home\.venv` (torch).
